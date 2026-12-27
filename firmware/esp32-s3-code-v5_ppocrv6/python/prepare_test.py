import shutil
import sys
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch
from esp_ppq import TorchExecutor
from esp_ppq.api import espdl_quantize_onnx

PROJECT = Path(__file__).resolve().parents[1]
EXPERIMENT = PROJECT.parents[1] / "experimentos_esp_dl" / "PP-OCRv6_tiny_rec_onnx"
DATA = PROJECT / "data"

sys.path.insert(0, str(EXPERIMENT))
from export_esp_dl import BUILD, SHAPE, preprocess, preprocess_bgr


def calibration_input(batch):
    return torch.from_numpy(preprocess(batch[0])[None])


def main():
    torch.set_num_threads(1)
    image = cv2.imread(str(PROJECT / "python" / "imgs" / "email.jpeg"))
    if image is None:
        raise FileNotFoundError("python/imgs/email.jpeg")
    word = preprocess_bgr(image[44:76, 201:275])
    pixels = np.floor(word * 16384 + 0.5).astype("<i2")
    paths = sorted((EXPERIMENT / "calibration").glob("*.png"))
    if len(paths) != 256:
        raise ValueError("Esperados os 256 recortes de prepare_calibration.py")

    loader = torch.utils.data.DataLoader(paths, batch_size=1, collate_fn=calibration_input)
    with TemporaryDirectory() as folder:
        model = shutil.copy(BUILD / "recognizer.onnx", folder)
        graph = espdl_quantize_onnx(
            onnx_import_file=model,
            espdl_export_file=str(Path(folder) / "reference.espdl"),
            calib_dataloader=loader,
            calib_steps=len(loader),
            input_shape=SHAPE,
            target="esp32s3",
            quant_type="w16a16",
            device="cpu",
            skip_export=True,
            error_report=False,
        )

    inputs = torch.from_numpy(pixels[None].astype(np.float32) / 16384)
    logits = TorchExecutor(graph=graph, device="cpu").forward(inputs)[0]
    chars = (BUILD / "ctc.txt").read_text(encoding="utf-8").splitlines()
    if len(chars) != 6906 or chars[0] != "" or chars[-1] != " " or any(len(c) > 1 for c in chars):
        raise ValueError("Vocabulário CTC incompatível")
    tokens = logits[0].argmax(-1).tolist()
    expected = "".join(chars[i] for i, _ in groupby(tokens) if i != 0)

    DATA.mkdir(exist_ok=True)
    shutil.copyfile(BUILD / "recognizer_esp32s3_w16a16.espdl", DATA / "recognizer.espdl")
    np.asarray([char.encode("utf-8") for char in chars], dtype="S5").tofile(DATA / "ctc.bin")
    pixels.transpose(1, 2, 0).tofile(DATA / "input.bin")
    (DATA / "expected.txt").write_text(expected, encoding="utf-8")
    print(f"Texto da imagem: tudo | ESP-PPQ W16A16: {expected!r}")


if __name__ == "__main__":
    main()
