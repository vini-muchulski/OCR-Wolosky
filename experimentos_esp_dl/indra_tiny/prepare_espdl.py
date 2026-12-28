from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper
from onnx.utils import Extractor

from export_esp_dl import BUILD, prune, save_and_inspect
from inspect_onnx import MIB
from validate_onnx import compare, recognition_mask, restore_detector_map, validate


def reference_session(model):
    del model.graph.value_info[:]
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def detector():
    model = onnx.load(BUILD / "detector_512.onnx")
    depth, = (node for node in model.graph.node if node.op_type == "DepthToSpace")
    raw_name = depth.output[0]
    extractor = Extractor(model)
    tail = reference_session(extractor.extract_model([raw_name], ["out"]))
    raw = np.linspace(-20, 20, 3 * 256 * 256, dtype=np.float32).reshape(1, 3, 256, 256)
    expected = tail.run(["out"], {raw_name: raw})[0]
    error = compare(expected, restore_detector_map(raw), "Softplus externo")
    print(f"DET | Softplus externo | erro máximo {error:.3e}")

    core = extractor.extract_model(["x"], [raw_name])
    graph = core.graph
    producer, = (node for node in graph.node if raw_name in node.output)
    producer.output[0] = "raw"
    graph.output[0].name = "raw"
    return core


def verify_mask(extractor, name):
    branch = reference_session(extractor.extract_model(["widths"], ["lengths", name]))
    for width in range(1, 641):
        widths = np.array([width], dtype=np.int64)
        lengths, mask = recognition_mask(widths)
        expected_lengths, expected_mask = branch.run(["lengths", name], {"widths": widths})
        np.testing.assert_array_equal(lengths, expected_lengths, err_msg=f"width={width}")
        np.testing.assert_array_equal(mask, expected_mask, err_msg=f"width={width}")
    print("REC | máscara e comprimentos idênticos para 640 larguras")


def replace_batch_norm(graph):
    index, = (i for i, node in enumerate(graph.node) if node.op_type == "BatchNormalization")
    node = graph.node[index]
    attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
    if attrs.get("training_mode", 0) or len(node.output) != 1:
        raise ValueError("BatchNormalization deve estar em modo de inferência")
    values = {v.name: v for v in graph.value_info}
    dims = values[node.input[0]].type.tensor_type.shape.dim
    tensors = {t.name: t for t in graph.initializer}
    gamma, beta, mean, variance = (numpy_helper.to_array(tensors[x]) for x in node.input[1:])
    if len(dims) != 3 or dims[1].dim_value != gamma.size:
        raise ValueError("Esperado BatchNormalization em [B,C,T]")
    scale = gamma / np.sqrt(variance + np.float32(attrs.get("epsilon", 1e-5)))
    bias = beta - mean * scale
    for name, array in (("bn_scale", scale), ("bn_bias", bias)):
        graph.initializer.append(numpy_helper.from_array(array.reshape(1, -1, 1), name))
    mul = helper.make_node("Mul", [node.input[0], "bn_scale"], ["bn_scaled"])
    add = helper.make_node("Add", ["bn_scaled", "bn_bias"], list(node.output))
    del graph.node[index]
    graph.node.insert(index, mul)
    graph.node.insert(index + 1, add)
    print(f"REC | BatchNormalization → Mul + Add | {gamma.size} canais")


def split_grouped_conv(graph):
    constants = {t.name: t for t in graph.initializer}
    nodes = []
    converted = 0
    for node in graph.node:
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if node.op_type != "Conv" or attrs.get("group") != 14:
            nodes.append(node)
            continue

        groups = attrs.pop("group")
        weights = numpy_helper.to_array(constants[node.input[1]])
        if weights.shape != (56, 4, 5):
            raise ValueError(f"{node.name}: pesos inesperados {weights.shape}")
        prefix = f"gc{converted}"
        sizes = f"{prefix}_sizes"
        graph.initializer.append(numpy_helper.from_array(np.full(groups, 4, dtype=np.int64), sizes))
        parts = [f"{prefix}_x{i}" for i in range(groups)]
        nodes.append(helper.make_node("Split", [node.input[0], sizes], parts, axis=1))
        outputs = []
        for i, part in enumerate(parts):
            inputs = [part]
            for j, param in enumerate(node.input[1:]):
                if param:
                    name = f"{prefix}_p{j}_{i}"
                    values = numpy_helper.to_array(constants[param])[4 * i:4 * (i + 1)]
                    graph.initializer.append(numpy_helper.from_array(values, name))
                    inputs.append(name)
            outputs.append(f"{prefix}_y{i}")
            nodes.append(helper.make_node("Conv", inputs, [outputs[-1]], group=1, **attrs))
        nodes.append(helper.make_node("Concat", outputs, list(node.output), axis=1))
        converted += 1
    if converted != 16:
        raise ValueError(f"Esperadas 16 convoluções com group=14, encontradas {converted}")
    del graph.node[:]
    graph.node.extend(nodes)
    print(f"REC | {converted} Conv agrupadas → Split + {converted * 14} Conv + Concat")


def recognizer():
    model = onnx.load(BUILD / "recognizer_640.onnx")
    producers = {name: node for node in model.graph.node for name in node.output}
    cast, = (node for node in model.graph.node
             if node.op_type == "Cast" and node.input[0] in producers
             and producers[node.input[0]].op_type == "Cast")
    mask_name = cast.output[0]
    extractor = Extractor(model)
    verify_mask(extractor, mask_name)
    core = extractor.extract_model(["x", mask_name], ["logits"])
    graph = core.graph
    graph.input[1].name = "mask"
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == mask_name:
                node.input[i] = "mask"
    replace_batch_norm(graph)
    split_grouped_conv(graph)
    return core


def prepare(model, name, path):
    prune(model.graph)
    for index, node in enumerate(model.graph.node):
        node.name = f"{node.op_type}.{index}"
    unsupported = {"Softplus", "BatchNormalization", "Cast", "Not", "Where"}
    remaining = unsupported.intersection(node.op_type for node in model.graph.node)
    if remaining:
        raise ValueError(f"{name}: operadores restantes {sorted(remaining)}")
    model = onnx.shape_inference.infer_shapes(model)
    return save_and_inspect(model, name, path)


def main():
    if not all((BUILD / name).is_file() for name in ("detector_512.onnx", "recognizer_640.onnx")):
        raise FileNotFoundError("Execute python export_esp_dl.py para gerar os grafos estáticos")
    with TemporaryDirectory(dir=BUILD) as temp:
        det_path = Path(temp) / "detector_512_espdl_ready.onnx"
        rec_path = Path(temp) / "recognizer_640_espdl_ready.onnx"
        det = prepare(detector(), "det", det_path)
        rec = prepare(recognizer(), "rec", rec_path)
        print(f"\nPicos DET + REC | A16/A16 {(det[1] + rec[1]) / MIB:.3f} MiB | "
              f"A8/A16 {(det[2] + rec[1]) / MIB:.3f} MiB")
        validate(det_path, rec_path)
        for path in (det_path, rec_path):
            print(path.replace(BUILD / path.name))


if __name__ == "__main__":
    main()
