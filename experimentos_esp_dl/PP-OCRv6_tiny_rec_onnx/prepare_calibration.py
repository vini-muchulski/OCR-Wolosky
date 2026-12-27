import json
import math
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parents[1] / "dataset-text-ocr" / "textocr_official_facebook"
OUTPUT = ROOT / "calibration"
SAMPLE_COUNT = 256
SEED = 42


def main():
    annotations = next(DATASET.rglob("TextOCR_0.1_train.json"), None)
    if annotations is None:
        raise FileNotFoundError(f"TextOCR_0.1_train.json não encontrado em {DATASET}")

    with annotations.open(encoding="utf-8") as file:
        data = json.load(file)

    candidates = [
        ann for ann in data["anns"].values()
        if ann["utf8_string"].strip() not in {"", "."}
    ]
    random.Random(SEED).shuffle(candidates)
    crops = []
    for ann in candidates:
        image = data["imgs"][str(ann["image_id"])]
        x, y, w, h = ann["bbox"]
        left, top = max(0, math.floor(x)), max(0, math.floor(y))
        right = min(image["width"], math.ceil(x + w))
        bottom = min(image["height"], math.ceil(y + h))
        if right <= left or bottom <= top:
            continue

        path = DATASET / "train_images" / Path(image["file_name"]).name
        if not path.is_file():
            raise FileNotFoundError(path)
        crops.append((path, (left, top, right, bottom)))
        if len(crops) == SAMPLE_COUNT:
            break

    if len(crops) < SAMPLE_COUNT:
        raise ValueError(f"Apenas {len(crops)} recortes válidos encontrados")

    OUTPUT.mkdir(exist_ok=True)
    for index, (path, box) in enumerate(crops):
        with Image.open(path) as image:
            crop = image.crop(box).convert("RGB")
            crop.save(OUTPUT / f"textocr_{index:04d}.png")

    print(f"{len(crops)} recortes salvos em {OUTPUT}")


if __name__ == "__main__":
    main()
