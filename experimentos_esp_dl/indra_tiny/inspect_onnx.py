import argparse
from collections import Counter
from math import prod
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

SOURCE = Path(__file__).resolve().parent / "hf_data"
MIB = 1024 ** 2


def describe(model, path, types_by_name):
    graph = model.graph
    print(f"\n{path.name} | {path.stat().st_size:,} B | IR {model.ir_version}")
    print("Opset:", ", ".join(f"{op.domain or 'ai.onnx'}={op.version}" for op in model.opset_import))
    for title, values in (("Entrada", graph.input), ("Saída", graph.output)):
        for value in values:
            tensor = value.type.tensor_type
            dims = [d.dim_value if d.HasField("dim_value") else d.dim_param or "?" for d in tensor.shape.dim]
            print(f"{title} {value.name} | {TensorProto.DataType.Name(tensor.elem_type)} {dims}")

    operators = Counter(node.op_type for node in graph.node)
    print("Operadores:", ", ".join(f"{op}={n}" for op, n in sorted(operators.items())))
    elements = Counter()
    for tensor in graph.initializer:
        elements[tensor.data_type] += prod(tensor.dims)
    for dtype, count in sorted(elements.items()):
        size = helper.tensor_dtype_to_np_dtype(dtype).itemsize
        print(f"Inicializadores {TensorProto.DataType.Name(dtype)} | {count:,} elementos | {count * size:,} B")

    initializers = {t.name: t for t in graph.initializer}
    constants = set(initializers)
    quantization = Counter()
    for node in graph.node:
        if all(not x or x in constants for x in node.input):
            constants.update(node.output)
        if node.op_type in {"QuantizeLinear", "DequantizeLinear", "DynamicQuantizeLinear"}:
            source = "constante" if node.input[0] in constants else "ativação"
            dtype = TensorProto.DataType.Name(types_by_name[node.input[0]])
            scale = initializers.get(node.input[1]) if len(node.input) > 1 else None
            scale_shape = tuple(scale.dims) if scale is not None else None
            quantization[node.op_type, source, dtype, scale_shape] += 1
    for (op, source, dtype, scale_shape), count in quantization.items():
        print(f"{op} | {source} {dtype} | escala {scale_shape}: {count}")
    for op in ("Conv", "MatMul", "Gemm"):
        types = Counter(tuple(TensorProto.DataType.Name(types_by_name[x]) for x in node.input[:2])
                        for node in graph.node if node.op_type == op)
        if types:
            print(f"{op} | tipos das duas entradas: {dict(types)}")
    return constants


def instrument(model, constants):
    graph = model.graph
    names = [name for node in graph.node for name in node.output if name and name not in constants]
    probe = onnx.ModelProto()
    probe.CopyFrom(model)
    outputs = []
    for i, name in enumerate(names):
        output = f"indra_probe_{i}"
        probe.graph.node.append(helper.make_node("Shape", [name], [output]))
        probe.graph.output.append(helper.make_tensor_value_info(output, TensorProto.INT64, [None]))
        outputs.append(output)

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.enable_cpu_mem_arena = False
    session = ort.InferenceSession(probe.SerializeToString(), options, providers=["CPUExecutionProvider"])
    return session, names, outputs


def profile(graph, shapes, types, constants):
    sizes = {}
    for name, shape in shapes.items():
        dtype = helper.tensor_dtype_to_np_dtype(types[name])
        size = dtype.itemsize
        sizes[name] = prod(shape) * np.array([size, 2, 1] if dtype.kind == "f" else [size] * 3, dtype=np.int64)

    uses = Counter(x for node in graph.node for x in node.input if x)
    uses.update(value.name for value in graph.output)
    live = sum((sizes[v.name] for v in graph.input if v.name not in constants), np.zeros(3, dtype=np.int64))
    peaks = live.copy()
    at = ["entrada"] * 3
    origins = {v.name: "entrada" for v in graph.input}
    for i, node in enumerate(graph.node):
        label = f"{node.op_type}.{i}"
        for name in node.output:
            if name in sizes:
                live += sizes[name]
                origins[name] = label
        for j in range(3):
            if live[j] > peaks[j]:
                peaks[j], at[j] = live[j], label
        for name in node.input:
            if name in sizes:
                uses[name] -= 1
                if not uses[name]:
                    live -= sizes[name]
        for name in node.output:
            if name in sizes and not uses[name]:
                live -= sizes[name]

    for name in sorted(sizes, key=lambda x: sizes[x][0], reverse=True)[:3]:
        print(f"  {origins[name]} {name} {shapes[name]} | {sizes[name][0] / MIB:.3f} MiB")
    for label, size, node in zip(("ONNX", "A16", "A8"), peaks, at):
        print(f"  Pico {label}: {size / MIB:.3f} MiB em {node}")
    return peaks


def inspect(name, dimensions, path=None):
    path = path or SOURCE / f"{name}.onnx"
    model = onnx.load(path)
    onnx.checker.check_model(model)
    inferred = onnx.shape_inference.infer_shapes(model).graph
    types_by_name = {v.name: v.type.tensor_type.elem_type
                     for v in (*inferred.input, *inferred.value_info, *inferred.output)}
    types_by_name.update((v.name, v.data_type) for v in inferred.initializer)
    constants = describe(model, path, types_by_name)
    session, names, outputs = instrument(model, constants)
    peaks = []
    for dim in dimensions:
        if name == "det":
            feed = {"x": np.zeros((1, 1, dim, dim), dtype=np.float32)}
        else:
            inputs = {v.name: v.shape for v in session.get_inputs()}
            feed = {"x": np.zeros((1, 1, inputs["x"][2], dim), dtype=np.float32)}
            if "mask" in inputs:
                feed["mask"] = np.ones(inputs["mask"], dtype=np.float32)
            else:
                feed["widths"] = np.array([dim], dtype=np.int64)
        measured = session.run(outputs, feed)
        shapes = {key: array.shape for key, array in feed.items()}
        shapes.update((key, tuple(map(int, shape))) for key, shape in zip(names, measured))
        print(f"\n{name.upper()} {feed['x'].shape} ->", {v.name: shapes[v.name] for v in model.graph.output})
        peaks.append(profile(model.graph, shapes, types_by_name, constants))
    return peaks


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--det", nargs="+", type=int, default=[512, 1024], help="Lados do DET")
    parser.add_argument("--rec", nargs="+", type=int, default=[320, 640, 1024], help="Larguras do REC")
    args = parser.parse_args()
    if any(x < 32 or x % 32 for x in args.det) or any(x < 64 or x % 8 for x in args.rec):
        parser.error("DET exige múltiplos de 32 e REC múltiplos de 8 a partir de 64 neste teste")
    det = inspect("det", args.det)
    rec = inspect("rec", args.rec)
    print("\nSoma dos picos de ativações para arenas separadas | DET A16 + REC A16 | DET A8 + REC A16")
    for side, d in zip(args.det, det):
        for width, r in zip(args.rec, rec):
            print(f"{side} + {width} | {(d[1] + r[1]) / MIB:.3f} MiB | {(d[2] + r[1]) / MIB:.3f} MiB")
    print("Estimativa do grafo ONNX, sem pesos, scratch, alinhamento, buffers externos ou Wi-Fi.")


if __name__ == "__main__":
    main()
