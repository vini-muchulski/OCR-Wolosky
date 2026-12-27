import json
import random
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent
DATASET = ROOT.parents[1] / "dataset-text-ocr" / "textocr_official_facebook"
OUTPUT = ROOT / "calibration" / "full_images"
SAMPLE_COUNT = 256
SEED = 42


def main():
    annotations = next(DATASET.rglob("TextOCR_0.1_train.json"), None)
    if annotations is None:
        raise FileNotFoundError(f"TextOCR_0.1_train.json não encontrado em {DATASET}")

    with annotations.open(encoding="utf-8") as file:
        data = json.load(file)

    candidates = sorted({Path(image["file_name"]).name for image in data["imgs"].values()})
    filenames = random.Random(SEED).sample(candidates, SAMPLE_COUNT)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for index, filename in enumerate(filenames):
        with Image.open(DATASET / "train_images" / filename) as image:
            image.convert("RGB").save(OUTPUT / f"textocr_{index:04d}.png")

    print(f"{len(filenames)} imagens completas salvas em {OUTPUT}")


if __name__ == "__main__":
    main()
