import json
import sys

import cv2
import numpy as np

from teste_inferencia import BASE_DIR, IMAGE_EXTENSIONS, INPUT_IMAGE_DIR, INPUT_SIZE, fnv1a32, letterbox

sys.path.insert(0, str(BASE_DIR.parents[2] / "teste_inferencia_tflite"))
from teste_inferencia_tflite import (
    STRIDES, TFLiteYuNetDetector, decode_yunet_boxes, dequantize_output, make_grid_priors, nms_numpy, sigmoid,
)

MODEL = BASE_DIR.parent / "data" / "yunet_n_detector_int8.tflite"
OUTPUT = BASE_DIR / "results_thresholds"
CASES = (("Ref", 0.25, 0.45), ("A", 0.35, 0.45), ("B", 0.25, 0.35), ("C", 0.35, 0.35))


def load_reference():
    log = BASE_DIR / "results_letterbox" / "results.txt"
    if not log.exists():
        return {}
    results = {}
    for entry in log.read_text(encoding="utf-8").split("\nImagem: ")[1:]:
        name, body = entry.split("\n", 1)
        results[name] = json.JSONDecoder().raw_decode(body.lstrip())[0]
    return results


def candidates(detector, canvas):
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    tensor = (rgb.astype(np.int16) - 128).astype(np.int8)[None]
    raw = detector.runner(images=tensor)
    hashes = {"input_fnv1a": fnv1a32(tensor.tobytes())}
    outputs = {}
    for kind in ("cls", "obj", "bbox"):
        keys = [f"{kind}_{stride}" for stride in STRIDES]
        hashes[f"{kind}_fnv1a"] = fnv1a32(b"".join(raw[key].tobytes() for key in keys))
        outputs[kind] = np.concatenate([
            dequantize_output(raw[key], detector.out_details[key]).ravel() for key in keys
        ])
    scores = sigmoid(outputs["cls"]) * sigmoid(outputs["obj"])
    priors = make_grid_priors([(INPUT_SIZE // stride,) * 2 for stride in STRIDES])
    boxes = decode_yunet_boxes(outputs["bbox"].reshape(-1, 4), priors, INPUT_SIZE, INPUT_SIZE)
    valid = np.flatnonzero((boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1]))
    order = valid[np.argsort(-scores[valid], kind="stable")[:1000]]
    return boxes[order], scores[order], hashes


def compare(detector, path, reference):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Não foi possível ler {path}")
    canvas, left, top, resized_w, resized_h = letterbox(image)
    boxes, scores, hashes = candidates(detector, canvas)
    height, width = image.shape[:2]
    panels = []
    counts = []
    for name, confidence, iou in CASES:
        selected = boxes[scores >= confidence]
        priority = -np.arange(len(selected))
        keep = nms_numpy(selected, priority, iou)[:256]
        counts.append(len(keep))
        panel = image.copy()
        for x1, y1, x2, y2 in selected[keep]:
            x1 = max(0, round((x1 - left) * width / resized_w))
            y1 = max(0, round((y1 - top) * height / resized_h))
            x2 = min(width - 1, round((x2 - left) * width / resized_w))
            y2 = min(height - 1, round((y2 - top) * height / resized_h))
            if x2 > x1 and y2 > y1:
                cv2.rectangle(panel, (x1, y1), (x2, y2), (0, 0, 255), 1)
        panel = cv2.copyMakeBorder(panel, 32, 0, 0, 0, cv2.BORDER_CONSTANT)
        title = f"{name} | conf {confidence:.2f} | IoU {iou:.2f} | {len(keep)} caixas"
        cv2.putText(panel, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(panel)
    grid = np.vstack((np.hstack(panels[:2]), np.hstack(panels[2:])))
    if not cv2.imwrite(str(OUTPUT / f"{path.stem}.png"), grid):
        raise OSError(f"Falha ao salvar comparação de {path.name}")
    parity = "sem referência"
    if reference:
        checks = {**hashes, "num_detections": counts[0]}
        differences = [key for key, value in checks.items() if reference.get(key) != value]
        parity = ", ".join(differences) if differences else "OK"
    print(f"{path.name:<24}", *counts, parity, sep="\t")
    return counts


def main():
    detector = TFLiteYuNetDetector(MODEL)
    reference = load_reference()
    OUTPUT.mkdir(exist_ok=True)
    print(f"{'Imagem':<24}\tRef\tA\tB\tC\tRef vs ESP32 (hashes e contagem)")
    totals = np.zeros(len(CASES), dtype=int)
    for path in sorted(INPUT_IMAGE_DIR.iterdir()):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS:
            totals += compare(detector, path, reference.get(path.name))
    print(f"{'Total':<24}", *totals, sep="\t")


if __name__ == "__main__":
    main()
