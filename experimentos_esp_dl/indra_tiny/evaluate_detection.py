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
from indra_ocr.ctc import peak_prob
from indra_ocr.pipeline import MIN_CONF
from indra_ocr.rec_preproc import crop_line, pad_batch
from matplotlib.patches import Rectangle
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parent
IMAGES = ROOT.parents[1] / "firmware" / "esp32-s3-code-v5_ppocrv6" / "python" / "imgs"
REFERENCES = ROOT / "results" / "results_txt" / "references.tsv"
if not REFERENCES.is_file():
    REFERENCES = ROOT / "results_txt" / "references.tsv"
if not REFERENCES.is_file():
    REFERENCES = ROOT / "references.tsv"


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


def letterbox(gray, side):
    h, w = gray.shape
    scale = side / max(h, w)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    x, y = (side - rw) // 2, (side - rh) // 2
    canvas = np.full((side, side), 255, dtype=np.uint8)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    canvas[y:y + rh, x:x + rw] = cv2.resize(gray, (rw, rh), interpolation=interpolation)
    return canvas


def recognition_inputs(ocr, gray, box, width):
    line = crop_line(gray, box[:4], height=ocr.height, window=ocr.window, max_width=width)
    tensor, widths = pad_batch([line], min_width=width)
    if tensor.shape != (1, 1, 96, width):
        raise ValueError(f"Entrada REC inesperada: {tensor.shape}")
    return {"x": tensor, "widths": widths}


def decode_ctc(vocab, ids, lengths, logits):
    sequence = ids[0, :int(lengths[0])]
    steps = np.flatnonzero((sequence != 0) & (np.diff(sequence, prepend=0) != 0))
    confidence = float(peak_prob(logits[0, steps]).mean()) if steps.size else 0.0
    text = vocab.decode(sequence[steps].tolist()) if confidence >= MIN_CONF else ""
    return text, confidence, []


def recognize_fixed(ocr, gray, box, width):
    feed = recognition_inputs(ocr, gray, box, width)
    return decode_ctc(ocr.vocab, *ocr.rec.run(["ids", "lengths", "logits"], feed))


def evaluate(ocr, references, output, *, square=False, rec_width=None):
    output.mkdir(parents=True, exist_ok=True)
    chars = words = edits = word_edits = correct = count = 0
    with (output / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "boxes", "det_ms", "rec_ms", "cer", "wer", "reference", "prediction"])
        for filename, reference in references:
            with Image.open(IMAGES / filename) as source:
                image = source.convert("RGB")
            gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
            if square:
                gray = letterbox(gray, ocr.long_side)
                image = Image.fromarray(gray).convert("RGB")
            start = perf_counter()
            boxes = ocr.detect(gray)
            detected = perf_counter()
            if len(boxes):
                boxes = reading_order(boxes)
            if rec_width is None:
                readings = ocr.recognize(gray, boxes, batch=1) if len(boxes) else []
            else:
                readings = [recognize_fixed(ocr, gray, box, rec_width) for box in boxes]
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
    return count, edits / chars, word_edits / words, correct


def simulate(ocr, references):
    ocr.long_side = 512
    root = ROOT / "results_esp32_512"
    rows = []
    for width in (None, 320, 640, 1024):
        label = str(width or "dynamic")
        print(f"\nDET 512×512 | REC 96×{label} | batch 1")
        metrics = evaluate(ocr, references, root / f"rec_{label}", square=True, rec_width=width)
        rows.append((label, *metrics))

    with (root / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["rec_width", "boxes", "cer", "wer", "exact_images", "images"])
        print(f"\n{'REC':>8} {'Regiões':>8} {'CER':>9} {'WER':>9} {'Exatas':>8}")
        for label, count, cer, wer, correct in rows:
            writer.writerow([label, count, cer, wer, correct, len(references)])
            print(f"{label:>8} {count:8} {cer:9.2%} {wer:9.2%} {correct:6}/{len(references)}")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--size", type=int, help="Lado maior do detector em pixels (padrão do meta.json)")
    mode.add_argument("--simulate-esp32", action="store_true", help="Comparar larguras do REC em grayscale 512×512")
    args = parser.parse_args()
    if args.size is not None and (args.size < 32 or args.size % 32):
        parser.error("--size deve ser um múltiplo positivo de 32")
    with REFERENCES.open(encoding="utf-8") as file:
        references = list(csv.reader(file, delimiter="\t"))
    cv2.setNumThreads(1)
    ocr = OrtOCR(ROOT / "hf_data", threads=1, adaptive=False, rec_int8=False)
    if args.simulate_esp32:
        simulate(ocr, references)
        return
    if args.size:
        ocr.long_side = args.size
    evaluate(ocr, references, ROOT / f"results_ocr_{ocr.long_side}")


if __name__ == "__main__":
    main()
