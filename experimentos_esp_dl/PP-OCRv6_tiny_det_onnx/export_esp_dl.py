import argparse
import shutil
from collections import Counter
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import yaml
from onnxsim import simplify

from prepare_calibration import OUTPUT as CALIBRATION_IMAGES, SAMPLE_COUNT

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "hf_data"
BUILD = ROOT / "build"
TEST_IMAGES = ROOT.parents[1] / "firmware" / "esp32-s3-code-v5_ppocrv6" / "python" / "imgs"
DEFAULT_SIZE = 640
FP32_ATOL = 1e-4
TRANSFORMS = yaml.safe_load((SOURCE / "inference.yml").read_text(encoding="utf-8"))["PreProcess"]["transform_ops"]
NORMALIZE = next(op["NormalizeImage"] for op in TRANSFORMS if "NormalizeImage" in op)
MEAN = np.array(NORMALIZE["mean"], dtype=np.float32)
STD = np.array(NORMALIZE["std"], dtype=np.float32)
VARIANTS = {"W8A8": "w8a8", "W8A16": "w8a16", "W16A16": "w16a16", "FP32": "none"}


def tensor_shape(value):
    tensor = value.type.tensor_type
    if not tensor.HasField("shape") or any(not d.HasField("dim_value") for d in tensor.shape.dim):
        raise ValueError(f"Dimensões indefinidas em {value.name}")
    return [d.dim_value for d in tensor.shape.dim]


def report_graph(graph):
    counts = Counter(node.op_type for node in graph.node)
    print("Operadores:", ", ".join(f"{op}={counts[op]}" for op in sorted(counts)))
    values = {v.name: v for v in [*graph.input, *graph.value_info, *graph.output]}
    remaining = Counter(name for node in graph.node for name in node.input)
    remaining.update(v.name for v in graph.output)
    live = {v.name: prod(tensor_shape(v)) for v in graph.input}
    peak = 0
    peak_node = ""
    largest = {}

    for node in graph.node:
        if node.op_type == "Constant":
            continue
        for name in node.output:
            if not name or not remaining[name]:
                continue
            if name not in values:
                raise ValueError(f"Dimensões ausentes para {name} em {node.name}")
            shape = tuple(tensor_shape(values[name]))
            live[name] = prod(shape)
            largest.setdefault(shape, node.name or node.op_type)
        current = sum(live.values())
        if current > peak:
            peak = current
            peak_node = node.name or node.op_type
        for name in node.input:
            remaining[name] -= 1
            if not remaining[name]:
                live.pop(name, None)

    print("Maiores ativações por formato | INT8 / INT16")
    for shape in sorted(largest, key=prod, reverse=True)[:5]:
        mib = prod(shape) / 1024**2
        print(f"{largest[shape]} {shape} | {mib:.3f} / {2 * mib:.3f} MiB")
    print(f"Pico teórico de ativações ONNX em {peak_node} (sem reutilização in-place)")
    print(f"INT8: {peak / 1024**2:.3f} MiB | INT16: {2 * peak / 1024**2:.3f} MiB")


def fuse_gelu(graph):
    nodes = graph.node
    scalars = {t.name: onnx.numpy_helper.to_array(t).item() for t in graph.initializer if not t.dims}
    uses = Counter(name for node in nodes for name in node.input)
    uses.update(v.name for v in graph.output)
    indices = [i for i, node in enumerate(nodes) if node.op_type == "Erf"]
    for i in reversed(indices):
        block = nodes[i - 1:i + 4]
        if [n.op_type for n in block] != ["Div", "Erf", "Add", "Mul", "Mul"]:
            raise ValueError(f"Série GELU inesperada em {nodes[i].name}")
        div, erf, add, mul, scale = block
        x = div.input[0]
        if not (
            erf.input[0] == div.output[0]
            and add.input[0] == erf.output[0]
            and list(mul.input) == [x, add.output[0]]
            and scale.input[0] == mul.output[0]
            and all(uses[n.output[0]] == 1 for n in block[:-1])
            and scalars.get(div.input[1]) == float(np.float32(np.sqrt(2)))
            and scalars.get(add.input[1]) == 1.0
            and scalars.get(scale.input[1]) == 0.5
        ):
            raise ValueError(f"GELU incompatível em {erf.name}")
        gelu = onnx.helper.make_node("Gelu", [x], list(scale.output), name=f"Gelu_{i}")
        del nodes[i - 1:i + 4]
        nodes.insert(i - 1, gelu)
    print(f"Sequências convertidas para Gelu: {len(indices)}")


def prepare_model(size=DEFAULT_SIZE):
    input_shape = [1, 3, size, size]
    model = onnx.load(SOURCE / "inference.onnx")
    model = onnx.version_converter.convert_version(model, 20)
    fuse_gelu(model.graph)
    input_name = model.graph.input[0].name
    model, valid = simplify(model, overwrite_input_shapes={input_name: input_shape})
    if not valid:
        raise ValueError("Falha na simplificação do ONNX")
    model = onnx.shape_inference.infer_shapes(model)
    onnx.checker.check_model(model)
    graph = model.graph
    (output,) = graph.output
    shape = tensor_shape(output)
    if tensor_shape(graph.input[0]) != input_shape or shape != [1, 1, size, size]:
        raise ValueError(f"Dimensões inesperadas: {tensor_shape(graph.input[0])} -> {shape}")
    if not any(node.op_type == "Sigmoid" and output.name in node.output for node in graph.node):
        raise ValueError("A saída do detector deve ser produzida por Sigmoid")

    report_graph(graph)
    validate_parity(model, size)
    BUILD.mkdir(exist_ok=True)
    path = BUILD / ("detector.onnx" if size == DEFAULT_SIZE else f"detector_{size}.onnx")
    onnx.save(model, path)
    print(f"{path} | {input_shape} -> {shape}")
    return path


def preprocess(path, size):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Imagem inválida: {path}")
    return preprocess_bgr(image, size)


def letterbox_bgr(image, size):
    h, w = image.shape[:2]
    scale = size / max(w, h)
    resized_w, resized_h = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (size - resized_w) // 2, (size - resized_h) // 2
    canvas = np.full((size, size, 3), 255, dtype=np.uint8)
    canvas[top:top + resized_h, left:left + resized_w] = cv2.resize(image, (resized_w, resized_h))
    return canvas, (slice(top, top + resized_h), slice(left, left + resized_w))


def normalize_bgr(canvas):
    tensor = (canvas.astype(np.float32) / 255.0 - MEAN) / STD
    return tensor.transpose(2, 0, 1)


def preprocess_bgr(image, size=DEFAULT_SIZE):
    canvas, _ = letterbox_bgr(image, size)
    return normalize_bgr(canvas)


def validate_parity(model, size):
    paths = sorted(p for p in TEST_IMAGES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not paths:
        raise ValueError(f"Nenhuma imagem de teste em {TEST_IMAGES}")

    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    providers = ["CPUExecutionProvider"]
    original = ort.InferenceSession(str(SOURCE / "inference.onnx"), options, providers=providers)
    prepared = ort.InferenceSession(model.SerializeToString(), options, providers=providers)
    errors = []
    print(f"Paridade FP32 | {len(paths)} imagens | tolerância absoluta={FP32_ATOL:g}")
    for path in paths:
        tensor = preprocess(path, size)[None]
        expected = original.run(None, {original.get_inputs()[0].name: tensor})[0]
        actual = prepared.run(None, {prepared.get_inputs()[0].name: tensor})[0]
        if expected.shape != actual.shape:
            raise ValueError(f"{path.name}: {expected.shape} != {actual.shape}")
        diff = np.abs(actual - expected)
        if not np.isfinite(diff).all():
            raise ValueError(f"Saída não finita em {path.name}")
        errors.append((diff.mean(dtype=np.float64), diff.max()))
        print(f"{path.name:<24} erro médio={errors[-1][0]:.3e} | máximo={errors[-1][1]:.3e}")

    means, maxima = zip(*errors)
    print(f"Global: erro médio={np.mean(means):.3e} | máximo={max(maxima):.3e}")
    if max(maxima) > FP32_ATOL:
        raise ValueError("Erro máximo acima da tolerância FP32")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=DEFAULT_SIZE, help="Lado da entrada em pixels (padrão: 640)")
    parser.add_argument("--calibration", type=Path, help="Pasta de calibração do detector")
    parser.add_argument("--variant", choices=VARIANTS, help="Exportar apenas a variante selecionada")
    args = parser.parse_args()
    if args.size <= 0 or args.size % 32:
        parser.error("--size deve ser um múltiplo positivo de 32")
    if args.variant and args.calibration is None:
        parser.error("--variant requer --calibration")
    model = prepare_model(args.size)
    if args.calibration is None:
        return

    build_variants(model, args.calibration, size=args.size, variant=args.variant, export=True)


def build_variants(model, calibration, *, size=DEFAULT_SIZE, variant=None, export):
    calibration = calibration.resolve()
    if calibration == CALIBRATION_IMAGES.parent:
        calibration = CALIBRATION_IMAGES
    if not calibration.is_dir():
        raise FileNotFoundError(f"Pasta ausente: {calibration}. Execute python prepare_calibration.py")
    paths = sorted(p for p in calibration.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if calibration == CALIBRATION_IMAGES and len(paths) != SAMPLE_COUNT:
        raise ValueError(f"Esperadas {SAMPLE_COUNT} imagens completas em {calibration}, encontradas {len(paths)}")
    if not 8 <= len(paths) <= 512:
        raise ValueError("Forneça de 8 a 512 imagens completas")

    from esp_ppq.api import espdl_quantize_onnx
    import torch

    def collate(batch):
        return torch.from_numpy(preprocess(batch[0], size)).unsqueeze(0)

    torch.set_num_threads(1)
    loader = torch.utils.data.DataLoader(paths, batch_size=1, collate_fn=collate)
    graphs = {}
    with TemporaryDirectory() as folder:
        for name, quant_type in VARIANTS.items():
            if variant and name != variant:
                continue
            print(f"PP-OCRv6 {name}", flush=True)
            source = shutil.copy(model, Path(folder) / model.name)
            output = BUILD / f"{model.stem}_esp32s3_{name.lower()}.espdl"
            try:
                graphs[name] = espdl_quantize_onnx(
                    onnx_import_file=str(source),
                    espdl_export_file=str(output),
                    calib_dataloader=loader,
                    calib_steps=len(loader),
                    input_shape=[1, 3, size, size],
                    target="esp32s3",
                    quant_type=quant_type,
                    device="cpu",
                    skip_export=not export,
                    error_report=export and quant_type != "none",
                )
            except (RuntimeError, ValueError, AssertionError) as error:
                if variant:
                    raise
                print(f"Falha no ESP-PPQ para {name}: {type(error).__name__}: {error}")
                continue
            if export:
                print(f"{output.name}: {output.stat().st_size / 1024**2:.2f} MiB")
    if not graphs:
        raise RuntimeError("Nenhuma variante do ESP-PPQ foi gerada")
    return graphs


if __name__ == "__main__":
    main()
