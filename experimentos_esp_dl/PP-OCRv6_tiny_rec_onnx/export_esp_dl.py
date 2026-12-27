import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import onnx
import yaml
from onnxsim import simplify

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "hf_data"
BUILD = ROOT / "build"
SHAPE = [1, 3, 48, 320]
VARIANTS = {"W8A8": "w8a8", "W8A16": "w8a16", "W16A16": "w16a16", "FP32": "none"}


def prepare_model():
    model = onnx.load(SOURCE / "inference.onnx")
    graph = model.graph
    nodes = graph.node
    softmax = nodes[-1]
    if softmax.op_type != "Softmax" or softmax.output[0] != graph.output[0].name:
        raise ValueError("Saída Softmax inesperada")
    graph.output[0].name = softmax.input[0]
    del nodes[-1]

    tensor_types = {v.name: v.type for v in graph.value_info}
    for i in range(len(nodes) - 1):
        squeeze, bn = nodes[i], nodes[i + 1]
        if squeeze.op_type != "Squeeze" or bn.op_type != "BatchNormalization":
            continue
        if list(squeeze.attribute[0].ints) != [2] or bn.input[0] != squeeze.output[0]:
            raise ValueError(f"Squeeze inesperado antes de {bn.name}")
        x, intermediate, output = squeeze.input[0], squeeze.output[0], bn.output[0]
        tensor_types[intermediate].CopyFrom(tensor_types[x])
        bn.input[0], bn.output[0] = x, intermediate
        squeeze.input[0], squeeze.output[0] = intermediate, output
        nodes.insert(i, nodes.pop(i + 1))

    model = onnx.version_converter.convert_version(model, 20)
    graph = model.graph
    nodes = graph.node

    constants = {t.name: onnx.numpy_helper.to_array(t) for t in graph.initializer}
    for i in reversed([i for i, node in enumerate(nodes) if node.op_type == "Erf"]):
        div, erf, add, mul, scale = nodes[i - 1:i + 4]
        x = div.input[0]
        if not (
            [div.op_type, add.op_type, mul.op_type, scale.op_type] == ["Div", "Add", "Mul", "Mul"]
            and erf.input[0] == div.output[0]
            and add.input[0] == erf.output[0]
            and list(mul.input) == [x, add.output[0]]
            and scale.input[0] == mul.output[0]
            and np.allclose([constants[n.input[1]].item() for n in (div, add, scale)], [np.sqrt(2), 1, 0.5])
        ):
            raise ValueError(f"GELU inesperada em {erf.name}")
        gelu = onnx.helper.make_node("Gelu", [x], list(scale.output), name=f"Gelu_{i}")
        del nodes[i - 1:i + 4]
        nodes.insert(i - 1, gelu)

    model, valid = simplify(model, overwrite_input_shapes={"x": SHAPE})
    if not valid:
        raise ValueError("Falha na simplificação do ONNX")
    onnx.checker.check_model(model)
    vocab = yaml.safe_load((SOURCE / "inference.yml").read_text(encoding="utf-8"))["PostProcess"]
    chars = ["", *vocab["character_dict"], " "]
    shape = [d.dim_value for d in model.graph.output[0].type.tensor_type.shape.dim]
    if shape != [1, 40, len(chars)]:
        raise ValueError(f"Saída incompatível com o vocabulário CTC: {shape}")
    BUILD.mkdir(exist_ok=True)
    path = BUILD / "recognizer.onnx"
    onnx.save(model, path)
    (BUILD / "ctc.txt").write_text("\n".join(chars) + "\n", encoding="utf-8")
    print(f"{path} | {SHAPE} -> {shape}")
    return path


def preprocess(path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Imagem inválida: {path}")
    return preprocess_bgr(image)


def preprocess_bgr(image):
    h, w = image.shape[:2]
    _, channels, height, width = SHAPE
    resized_width = min(width, (w * height + h - 1) // h)
    resized = cv2.resize(image, (resized_width, height))
    tensor = np.zeros((channels, height, width), dtype=np.float32)
    tensor[:, :, :resized_width] = resized.transpose(2, 0, 1).astype(np.float32) / 127.5 - 1
    return tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--calibration", type=Path, help="Pasta de recortes para exportar todas as variantes")
    args = parser.parse_args()
    model = prepare_model()
    if args.calibration is None:
        return

    build_variants(model, args.calibration, export=True)


def build_variants(model, calibration, *, export):
    paths = sorted(p for p in calibration.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not 8 <= len(paths) <= 512:
        raise ValueError("Forneça de 8 a 512 recortes de palavras")

    from esp_ppq.api import espdl_quantize_onnx
    import torch

    def collate(batch):
        return torch.from_numpy(preprocess(batch[0])).unsqueeze(0)

    torch.set_num_threads(1)
    loader = torch.utils.data.DataLoader(paths, batch_size=1, collate_fn=collate)
    graphs = {}
    with TemporaryDirectory() as folder:
        for name, quant_type in VARIANTS.items():
            print(f"PP-OCRv6 {name}", flush=True)
            source = shutil.copy(model, Path(folder) / model.name)
            output = BUILD / f"recognizer_esp32s3_{name.lower()}.espdl"
            try:
                graphs[name] = espdl_quantize_onnx(
                    onnx_import_file=str(source),
                    espdl_export_file=str(output),
                    calib_dataloader=loader,
                    calib_steps=len(loader),
                    input_shape=SHAPE,
                    target="esp32s3",
                    quant_type=quant_type,
                    device="cpu",
                    skip_export=not export,
                    error_report=export and quant_type != "none",
                )
            except (RuntimeError, ValueError, AssertionError) as error:
                print(f"Falha no ESP-PPQ para {name}: {type(error).__name__}: {error}")
                continue
            if export:
                print(f"{output.name}: {output.stat().st_size / 1024**2:.2f} MiB")
    if not graphs:
        raise RuntimeError("Nenhuma variante do ESP-PPQ foi gerada")
    return graphs


if __name__ == "__main__":
    main()
