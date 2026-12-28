import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from indra_ocr import OrtOCR
from indra_ocr.det_post import page_to_input
from PIL import Image

from evaluate_detection import ROOT, letterbox, recognition_inputs
from validate_onnx import recognition_mask

DATASET = ROOT.parents[1] / "dataset-text-ocr" / "textocr_official_facebook"
OUTPUT = ROOT / "calibration"
SAMPLE_COUNT = 256
SEED = 42


def training_images(rng):
    with (DATASET / "TextOCR_0.1_train.json").open(encoding="utf-8") as file:
        images = json.load(file)["imgs"]
    names = sorted({Path(image["file_name"]).name for image in images.values()})
    rng.shuffle(names)
    return names


def select_line(ocr, gray, histogram, rng):
    candidates = []
    for box in ocr.detect(gray):
        x0, y0, x1, y1 = box[:4]
        if x1 - x0 < y1 - y0 or y1 - y0 < 4:
            continue
        inputs = recognition_inputs(ocr, gray, box, 640)
        width = int(inputs["widths"][0])
        group = (width - 1) // 160
        candidates.append((group, width, box, inputs["x"][0]))
    if not candidates:
        return None
    rng.shuffle(candidates)
    return min(candidates, key=lambda item: histogram[item[0]])


def main():
    cv2.setNumThreads(1)
    rng = random.Random(SEED)
    names = training_images(rng)
    ocr = OrtOCR(ROOT / "hf_data", threads=1, adaptive=False, rec_int8=False)
    ocr.long_side = 512
    det = np.empty((SAMPLE_COUNT, 1, 512, 512), dtype=np.float32)
    rec = np.empty((SAMPLE_COUNT, 1, 96, 640), dtype=np.float32)
    histogram = Counter()
    sources, widths, boxes = [], [], []
    for i, filename in enumerate(names):
        with Image.open(DATASET / "train_images" / filename) as image:
            gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        canvas = letterbox(gray, 512)
        if i < SAMPLE_COUNT:
            det[i, 0], _ = page_to_input(canvas, 512)
        selected = select_line(ocr, canvas, histogram, rng)
        if selected is None:
            continue
        group, width, box, tensor = selected
        rec[len(widths)] = tensor
        histogram[group] += 1
        widths.append(width)
        boxes.append(box[:4])
        sources.append(filename)
        if len(widths) % 32 == 0:
            print(f"{i + 1} imagens de treino examinadas | REC {len(widths)}/{SAMPLE_COUNT}")
        if len(widths) == SAMPLE_COUNT:
            break
    if len(widths) != SAMPLE_COUNT:
        raise ValueError(f"Apenas {len(widths)} linhas válidas no treino")

    widths = np.asarray(widths, dtype=np.int64)
    _, masks = recognition_mask(widths)
    OUTPUT.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT) as temp:
        det_path = Path(temp) / "det.npz"
        rec_path = Path(temp) / "rec.npz"
        np.savez_compressed(det_path, x=det, sources=names[:SAMPLE_COUNT])
        np.savez_compressed(rec_path, x=rec, mask=masks, widths=widths, sources=sources, boxes=boxes)
        for path in (det_path, rec_path):
            print(path.replace(OUTPUT / path.name))
    print(f"DET x={det.shape} | REC x={rec.shape} mask={masks.shape}")
    print("REC por largura útil:", {f"{i * 160 + 1}-{(i + 1) * 160}": histogram[i] for i in range(4)})


if __name__ == "__main__":
    main()
