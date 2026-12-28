import argparse
import csv
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch
from esp_ppq import TorchExecutor
from indra_ocr import OrtOCR
from indra_ocr.det_post import page_to_input
from PIL import Image
from rapidfuzz.distance import Levenshtein

from evaluate_detection import (
    IMAGES, REFERENCES, ROOT, decode_ctc, letterbox, normalize, plot, recognition_inputs, recognize_fixed,
)
from quantize_espdl import quantize
from validate_onnx import boxes_from_map, recognition_mask, restore_detector_map

OUTPUT = ROOT / "results" / "results_quantization"


def executor(model, variant):
    torch.manual_seed(42)
    return TorchExecutor(graph=quantize(model, variant, simulate=True), device="cpu")


def match_boxes(reference, boxes):
    pairs = []
    for i, a in enumerate(reference):
        for j, b in enumerate(boxes):
            overlap = np.minimum(a[2:4], b[2:4]) - np.maximum(a[:2], b[:2])
            intersection = np.maximum(overlap, 0).prod()
            union = (a[2:4] - a[:2]).prod() + (b[2:4] - b[:2]).prod() - intersection
            if union > 0 and intersection / union >= 0.5:
                pairs.append((intersection / union, i, j))
    used_ref, used_pred = set(), set()
    scores = []
    for score, i, j in sorted(pairs, reverse=True):
        if i not in used_ref and j not in used_pred:
            used_ref.add(i)
            used_pred.add(j)
            scores.append(float(score))
    return scores


def read_quantized(ocr, rec, gray, box):
    feed = recognition_inputs(ocr, gray, box, 640)
    lengths, mask = recognition_mask(feed["widths"])
    inputs = {"x": torch.from_numpy(feed["x"]), "mask": torch.from_numpy(mask)}
    logits = rec.forward(inputs)[0].detach().cpu().numpy()
    if logits.shape != (1, 160, 1698) or not np.isfinite(logits).all():
        raise ValueError(f"Logits REC inválidos: {logits.shape}, esperado (1, 160, 1698) e valores finitos")
    return decode_ctc(ocr.vocab, logits.argmax(axis=-1), lengths, logits)


def evaluate(ocr, references, variant, det, rec):
    totals = {}
    for filename, target in references:
        with Image.open(IMAGES / filename) as image:
            gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        gray = letterbox(gray, 512)
        x = page_to_input(gray, 512)[0][None, None]
        original = ocr.det.run(["out"], {"x": x})[0]
        output = original
        if det is not None:
            raw = det.forward(torch.from_numpy(x))[0].detach().cpu().numpy()
            if raw.shape != original.shape or not np.isfinite(raw).all():
                raise ValueError(f"Mapa DET inválido: {raw.shape}")
            output = restore_detector_map(raw)
        mae = np.abs(original - output).mean(axis=(0, 2, 3))
        reference = boxes_from_map(original.copy())
        boxes = boxes_from_map(output.copy())
        scores = match_boxes(reference, boxes)
        print(f"{variant} {filename} | regiões {len(boxes)}/{len(reference)} | pares IoU>=0.5 {len(scores)} "
              f"| MAE por canal {mae}")
        target = normalize(target)
        for name, reader in (("FP32", None), ("W16A16", rec)):
            if reader is not None and variant == "W8A16":
                continue
            key = f"det_{variant}_rec_{name}"
            folder = OUTPUT / key
            folder.mkdir(parents=True, exist_ok=True)
            readings = [recognize_fixed(ocr, gray, box, 640) if reader is None
                        else read_quantized(ocr, reader, gray, box) for box in boxes]
            prediction = normalize(" ".join(text for text, _, _ in readings))
            edits = Levenshtein.distance(target, prediction)
            word_edits = Levenshtein.distance(target.split(), prediction.split())
            total = totals.setdefault(key, Counter())
            total.update(chars=len(target), words=len(target.split()), edits=edits, word_edits=word_edits,
                         regions=len(boxes), matches=len(scores), iou=sum(scores))
            plot(folder / f"{Path(filename).stem}.png", Image.fromarray(gray).convert("RGB"), boxes,
                 readings, edits / len(target), word_edits / len(target.split()))
            print(f"  REC {name} | {prediction}")
    return totals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--w16-only", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    ocr = OrtOCR(ROOT / "hf_data", threads=1, adaptive=False, rec_int8=False)
    with REFERENCES.open(encoding="utf-8") as file:
        references = list(csv.reader(file, delimiter="\t"))
    rec = executor("rec", "W16A16")
    results = {}
    variants = ("FP32", "W16A16") if args.w16_only else ("FP32", "W8A8", "W8A16", "W16A16")
    for variant in variants:
        det = None if variant == "FP32" else executor("det", variant)
        with torch.no_grad():
            results.update(evaluate(ocr, references, variant, det, rec))
    print("\nESP-PPQ simulado         Regiões  Pares  IoU médio      CER      WER")
    for key, t in results.items():
        iou = t["iou"] / t["matches"] if t["matches"] else float("nan")
        print(f"{key:<23} {t['regions']:7} {t['matches']:6} {iou:10.3f} "
              f"{t['edits']/t['chars']:8.2%} {t['word_edits']/t['words']:8.2%}")
    print(OUTPUT)


if __name__ == "__main__":
    main()
