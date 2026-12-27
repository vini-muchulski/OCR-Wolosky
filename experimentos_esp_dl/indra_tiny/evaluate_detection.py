import argparse
import csv
import textwrap
import unicodedata
from pathlib import Path
from time import perf_counter

import cv2
import matplotlib.pyplot as plt
import numpy as np
from indra_ocr import OrtOCR
from matplotlib.patches import Rectangle
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT.parents[1] / "firmware" / "esp32-s3-code-v5_ppocrv6" / "python" / "imgs"


def normalize(text):
    return " ".join(unicodedata.normalize("NFC", text).split())


def reading_order(boxes):
    rows = []
    for box in sorted(boxes, key=lambda b: b[1] + b[3]):
        if not rows or (box[1] + box[3]) / 2 >= rows[-1][0][3]:
            rows.append([])
        rows[-1].append(box)
    return np.array([box for row in rows for box in sorted(row, key=lambda b: b[0])], dtype=boxes.dtype)


def plot(path, image, boxes, readings, cer, wer):
    labels = []
    for i, (text, conf, _) in enumerate(readings, 1):
        label = f"L{i:02}  {conf:.2f}   {text or '∅'}"
        labels.extend(textwrap.wrap(label, 100, subsequent_indent=" " * 12, replace_whitespace=False))
    top = max(2, min(9, 11 * image.height / image.width))
    bottom = max(0.6, 0.27 * len(labels))
    fig, (ax, caption) = plt.subplots(2, figsize=(11, top + bottom + 0.6),
                                      height_ratios=(top, bottom), layout="constrained")
    ax.imshow(image)
    ax.set_title(f"{path.stem} · {len(boxes)} regiões · CER {cer:.2%} · WER {wer:.2%}")
    ax.axis("off")
    for i, (x0, y0, x1, y1, _) in enumerate(boxes, 1):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor="red"))
        ax.text(x0, (y0 + y1) / 2, f"{i:02}", ha="right", va="center", color="darkred",
                fontsize=8, bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
    caption.axis("off")
    caption.text(0, 1, "\n".join(labels), va="top", color="darkgreen", family="DejaVu Sans Mono",
                 parse_math=False)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def evaluate(ocr, references, output):
    output.mkdir(parents=True, exist_ok=True)
    chars = words = edits = word_edits = correct = count = 0
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "boxes", "det_ms", "rec_ms", "cer", "wer", "reference", "prediction"])
        for filename, reference in references:
            with Image.open(IMAGES / filename) as source:
                image = source.convert("RGB")
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            start = perf_counter()
            boxes = ocr.detect(gray)
            detected = perf_counter()
            if len(boxes):
                boxes = reading_order(boxes)
            readings = ocr.recognize(gray, boxes, batch=1) if len(boxes) else []
            end = perf_counter()
            det_ms, rec_ms = 1000 * (detected - start), 1000 * (end - detected)
            prediction = normalize(" ".join(text for text, _, _ in readings))
            reference = normalize(reference)
            distance = Levenshtein.distance(reference, prediction)
            word_distance = Levenshtein.distance(reference.split(), prediction.split())
            cer, wer = distance / len(reference), word_distance / len(reference.split())
            edits += distance
            word_edits += word_distance
            chars += len(reference)
            words += len(reference.split())
            correct += prediction == reference
            count += len(boxes)
            writer.writerow([filename, len(boxes), f"{det_ms:.2f}", f"{rec_ms:.2f}", cer, wer, reference, prediction])
            print(f"\n{filename} | {len(boxes)} regiões | DET {det_ms:.1f} ms | REC {rec_ms:.1f} ms | "
                  f"CER {cer:.2%} | WER {wer:.2%}")
            for i, (text, conf, _) in enumerate(readings, 1):
                print(f"  L{i:02} [{conf:.2f}] {text}")
            plot(output / f"{Path(filename).stem}.png", image, boxes, readings, cer, wer)
    print(f"\nDET {ocr.long_side} | {count} regiões | CER {edits / chars:.2%} | "
          f"WER {word_edits / words:.2%} | imagens exatas {correct}/{len(references)}")
    print(f"Resultados: {output}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, help="Lado maior do detector em pixels (padrão do meta.json)")
    args = parser.parse_args()
    if args.size is not None and (args.size < 32 or args.size % 32):
        parser.error("--size deve ser um múltiplo positivo de 32")
    with (ROOT / "references.tsv").open(encoding="utf-8") as file:
        references = list(csv.reader(file, delimiter="\t"))
    cv2.setNumThreads(1)
    ocr = OrtOCR(ROOT / "hf_data", threads=1, adaptive=False, rec_int8=False)
    if args.size:
        ocr.long_side = args.size
    evaluate(ocr, references, ROOT / f"results_ocr_{ocr.long_side}")


if __name__ == "__main__":
    main()
