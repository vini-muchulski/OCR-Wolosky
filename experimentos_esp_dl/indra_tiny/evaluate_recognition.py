import csv
import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import yaml
from indra_ocr import OrtOCR
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parents[1] / "dataset-text-ocr" / "textocr_official_facebook"
PP_REC = ROOT.parent / "PP-OCRv6_tiny_rec_onnx"
SAMPLES = 1000
SEED = 42


def validation_samples():
    config = json.loads((PP_REC / "weights/ocr_config.json").read_text(encoding="utf-8"))
    vocab = yaml.safe_load((PP_REC / "hf_data/inference.yml").read_text(encoding="utf-8"))
    alphabet = set(config["index_to_char"][2:]).intersection([*vocab["PostProcess"]["character_dict"], " "])
    steps = config["max_width"] // config["output_stride"]
    with (DATASET / "TextOCR_0.1_val.json").open(encoding="utf-8") as file:
        data = json.load(file)
    candidates = []
    for ann in data["anns"].values():
        text = ann["utf8_string"]
        if not text.strip() or text == "." or not alphabet.issuperset(text):
            continue
        if len(text) + sum(a == b for a, b in zip(text, text[1:])) > steps:
            continue
        image = data["imgs"][str(ann["image_id"])]
        x, y, w, h = ann["bbox"]
        left, top = max(0, math.floor(x)), max(0, math.floor(y))
        right = min(image["width"], math.ceil(x + w))
        bottom = min(image["height"], math.ceil(y + h))
        if right > left and bottom > top:
            candidates.append((image["file_name"], (left, top, right, bottom), text))
    return random.Random(SEED).sample(candidates, SAMPLES)


def main():
    samples = validation_samples()
    cv2.setNumThreads(1)
    ocr = OrtOCR(ROOT / "hf_data", threads=1, rec_int8=False)
    output = ROOT / "results_textocr"
    output.mkdir(exist_ok=True)
    edits = chars = correct = empty = 0
    with (output / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "left", "top", "right", "bottom", "reference", "prediction", "confidence"])
        for i, (filename, box, target) in enumerate(samples, 1):
            with Image.open(DATASET / "train_images" / Path(filename).name) as image:
                crop = image.crop(box).convert("RGB")
            gray = cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2GRAY)
            region = np.array([[0, 0, crop.width, crop.height, 1]], dtype=np.float32)
            text, confidence, _ = ocr.recognize(gray, region, batch=1)[0]
            writer.writerow([filename, *box, target, text, confidence])
            edits += Levenshtein.distance(target, text)
            chars += len(target)
            correct += text == target
            empty += not text
            if i % 100 == 0:
                print(f"TextOCR val {i}/{len(samples)} | CER {edits / chars:.2%} | acerto exato {correct / i:.2%}")
    print(f"Leituras vazias: {empty} | Resultados: {output}")


if __name__ == "__main__":
    main()
