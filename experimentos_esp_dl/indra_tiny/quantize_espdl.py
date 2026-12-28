import argparse
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import torch
from esp_ppq.api import espdl_quantize_onnx
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
BUILD = ROOT / "build"
MODELS = {"det": "detector_512", "rec": "recognizer_640"}
DEFAULT_VARIANT = {"det": "W8A8", "rec": "W16A16"}


def calibration(model, path):
    archive = ROOT / "calibration" / f"{model}.npz"
    if not archive.is_file():
        raise FileNotFoundError(f"Falta {archive}. Execute prepare_calibration.py no ambiente Indra.")
    graph = onnx.load(path).graph
    inputs = [v.name for v in graph.input]
    expected = ["x"] if model == "det" else ["x", "mask"]
    if inputs != expected:
        raise ValueError(f"Entradas ONNX {inputs}, esperadas {expected}")

    tensors = []
    with np.load(archive, allow_pickle=False) as data:
        for value in graph.input:
            array = data[value.name]
            shape = tuple(d.dim_value for d in value.type.tensor_type.shape.dim)
            if shape[0] != 1 or array.shape != (256, *shape[1:]) or array.dtype != np.float32:
                raise ValueError(f"{value.name}: calibração {array.shape} {array.dtype}, ONNX {shape}")
            if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
                raise ValueError(f"{value.name}: esperado intervalo [0, 1] com valores finitos")
            if value.name == "mask":
                widths = data["widths"]
                if widths.shape != (256,) or widths.min() < 1 or widths.max() > 640:
                    raise ValueError("Larguras de calibração inválidas")
                mask = np.arange(160) < ((widths[:, None, None] + 3) // 4)
                np.testing.assert_array_equal(array, mask.astype(np.float32))
            tensors.append(torch.from_numpy(array))
            print(f"{value.name} | {array.shape} | {array.dtype}")
    dataset = tensors[0] if model == "det" else TensorDataset(*tensors)
    loader = DataLoader(dataset, batch_size=1, shuffle=False)
    return loader, [tensor[:1].clone() for tensor in tensors]


def quantize(model, variant, *, simulate=False):
    stem = MODELS[model]
    path = BUILD / f"{stem}_espdl_ready.onnx"
    if not path.is_file():
        raise FileNotFoundError(f"Falta {path}. Execute prepare_espdl.py no ambiente Indra.")
    loader, inputs = calibration(model, path)
    shapes = [list(t.shape) for t in inputs]
    print(f"Indra Tiny {model.upper()} | ESP32-S3 {variant} | {len(loader)} amostras")
    with TemporaryDirectory(dir=BUILD) as temp:
        source = shutil.copy(path, Path(temp) / path.name)
        if model == "rec":
            onnx_model = onnx.load(source)
            for node in onnx_model.graph.node:
                if node.op_type == "Gather" and "logits" in node.output:
                    for attr in node.attribute:
                        if attr.name == "axis" and attr.i == -1:
                            attr.i = 2
                            print("REC | Gather dos logits: eixo -1 → 2")
            onnx.save(onnx_model, source)
        output = Path(temp) / f"{stem}_esp32s3_{variant.lower()}.espdl"
        graph = espdl_quantize_onnx(
            onnx_import_file=str(source),
            espdl_export_file=str(output),
            calib_dataloader=loader,
            calib_steps=len(loader),
            input_shape=shapes[0] if model == "det" else shapes,
            inputs=inputs,
            target="esp32s3",
            quant_type=variant.lower(),
            device="cpu",
            error_report=not simulate,
            skip_export=simulate,
            export_config=True,
        )
        if simulate:
            return graph
        files = [output.with_suffix(ext) for ext in (".info", ".json", ".espdl")]
        for file in files:
            if not file.is_file() or not file.stat().st_size:
                raise RuntimeError(f"Saída ausente ou vazia: {file.name}")
        if model == "rec":
            info = files[0].read_text(encoding="utf-8")
            if "group = 14," in info or "1x160x1698]" not in info:
                raise ValueError("REC incompatível. Execute prepare_espdl.py e confira group e Gather.")
        for file in files:
            result = file.replace(BUILD / file.name)
            print(f"{result} | {result.stat().st_size:,} B")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=MODELS, default="det")
    parser.add_argument("--variant", choices=["W8A8", "W8A16", "W16A16"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(42)
    quantize(args.model, args.variant or DEFAULT_VARIANT[args.model])


if __name__ == "__main__":
    main()
