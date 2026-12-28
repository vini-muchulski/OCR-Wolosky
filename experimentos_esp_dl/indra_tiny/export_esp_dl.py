import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

from inspect_onnx import SOURCE, inspect
from validate_onnx import validate

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
REGISTRY = (ROOT.parents[1] / "firmware/esp32-s3-code-v6_ppocrv6/.pio/build/esp32s3"
            / "esp-idf/espressif__esp-dl/dl_module_register.inc")
SHAPES = {
    "det": {"x": [1, 1, 512, 512], "out": [1, 3, 256, 256]},
    "rec": {"x": [1, 1, 96, 640], "widths": [1], "logits": [1, 160, 1698], "lengths": [1]},
}


def prune(graph):
    needed = {value.name for value in graph.output}
    kept = []
    for node in reversed(graph.node):
        if needed.intersection(node.output):
            kept.append(node)
            needed.update(x for x in node.input if x)
    tensors = [t for t in graph.initializer if t.name in needed]
    del graph.node[:]
    graph.node.extend(reversed(kept))
    del graph.initializer[:]
    graph.initializer.extend(tensors)
    del graph.value_info[:]


def static_shape(value):
    tensor = value.type.tensor_type
    return tensor.HasField("shape") and all(d.HasField("dim_value") for d in tensor.shape.dim)


def fold_constants(model, feed):
    while True:
        model = onnx.shape_inference.infer_shapes(model)
        graph = model.graph
        values = {v.name: v for v in (*graph.input, *graph.value_info, *graph.output)}
        known = {t.name for t in graph.initializer}
        boundary = set()
        dynamic = []
        for node in graph.node:
            fixed = all(not name or name in known for name in node.input)
            if node.op_type == "Shape" and node.input[0] in values:
                fixed |= static_shape(values[node.input[0]])
            if fixed:
                known.update(node.output)
            else:
                dynamic.append(node)
                boundary.update(node.input)
        if len(dynamic) == len(graph.node):
            return model

        boundary.update(v.name for v in graph.output)
        names = sorted((known & boundary) - {t.name for t in graph.initializer} - {""})
        probe = onnx.ModelProto()
        probe.CopyFrom(model)
        del probe.graph.output[:]
        probe.graph.output.extend(values[name] for name in names)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(probe.SerializeToString(), options, providers=["CPUExecutionProvider"])
        arrays = session.run(names, feed)
        del graph.node[:]
        graph.node.extend(dynamic)
        graph.initializer.extend(numpy_helper.from_array(a, n) for n, a in zip(names, arrays))
        prune(graph)


def fuse_gelu(graph):
    scalar = {t.name: numpy_helper.to_array(t).item() for t in graph.initializer if not t.dims}
    producers = {name: node for node in graph.node for name in node.output}
    fused = 0
    for node in graph.node:
        if node.op_type != "Mul" or scalar.get(node.input[1]) != 0.5:
            continue
        mul = producers.get(node.input[0])
        if mul is None or mul.op_type != "Mul":
            continue
        x, branch = mul.input
        add = producers.get(branch)
        if add is None or add.op_type != "Add" or scalar.get(add.input[1]) != 1:
            continue
        erf = producers.get(add.input[0])
        if erf is None or erf.op_type != "Erf":
            continue
        div = producers.get(erf.input[0])
        if div is None or div.op_type != "Div" or div.input[0] != x:
            continue
        if scalar.get(div.input[1]) != float(np.float32(np.sqrt(2))):
            continue
        node.CopyFrom(helper.make_node("Gelu", [x], list(node.output), name=node.name))
        fused += 1
    prune(graph)
    print(f"Sequências Gelu fundidas: {fused}")


def prepare(name, path):
    model = onnx.load(SOURCE / f"{name}.onnx")
    onnx.checker.check_model(model)
    graph = model.graph
    shapes = SHAPES[name]
    if name == "rec":
        ids = next(v for v in graph.output if v.name == "ids")
        argmax = next(n for n in graph.node if "ids" in n.output)
        attrs = {a.name: helper.get_attribute_value(a) for a in argmax.attribute}
        if (argmax.op_type != "ArgMax" or argmax.input[0] != "logits"
                or attrs.get("axis", 0) not in (-1, 2) or attrs.get("select_last_index", 0)):
            raise ValueError("ArgMax do REC incompatível com o decodificador externo")
        graph.output.remove(ids)
    for value in (*graph.input, *graph.output):
        dims = value.type.tensor_type.shape.dim
        del dims[:]
        for size in shapes[value.name]:
            dims.add().dim_value = size
    prune(graph)
    feed = {"x": np.zeros(shapes["x"], dtype=np.float32)}
    if name == "rec":
        feed["widths"] = np.array([640], dtype=np.int64)
    model = fold_constants(model, feed)
    fuse_gelu(model.graph)
    model = onnx.shape_inference.infer_shapes(model)
    graph = model.graph
    for i, node in enumerate(graph.node):
        node.name = f"{node.op_type}.{i}"
    if any(n.op_type == "DequantizeLinear" for n in graph.node):
        raise ValueError("DequantizeLinear residual no grafo")
    if any(t.data_type in (TensorProto.FLOAT16, TensorProto.INT8) for t in graph.initializer):
        raise ValueError("Há inicializadores FP16 ou INT8 após a materialização")
    return save_and_inspect(model, name, path)


def save_and_inspect(model, name, path):
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    ops = {n.op_type for n in model.graph.node}
    if REGISTRY.is_file():
        registered = set(re.findall(r'register_module\("([^"]+)"', REGISTRY.read_text(encoding="utf-8")))
        print("Sem registro direto na v6:", ", ".join(sorted(ops - registered)) or "nenhum")
    else:
        print("Registro ESP-DL da v6 ausente. Verifique os operadores manualmente.")
    return inspect(name, [SHAPES[name]["x"][-1]], path)[0]


def main():
    BUILD.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=BUILD) as temp:
        det_path = Path(temp) / "detector_512.onnx"
        rec_path = Path(temp) / "recognizer_640.onnx"
        det = prepare("det", det_path)
        rec = prepare("rec", rec_path)
        print(f"\nPicos DET + REC | A16/A16 {(det[1] + rec[1]) / 2**20:.3f} MiB | "
              f"A8/A16 {(det[2] + rec[1]) / 2**20:.3f} MiB")
        validate(det_path, rec_path)
        for path in (det_path, rec_path):
            print(path.replace(BUILD / path.name))


if __name__ == "__main__":
    main()
