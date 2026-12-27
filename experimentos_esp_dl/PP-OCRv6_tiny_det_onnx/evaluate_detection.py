import csv
import sys

import cv2
import numpy as np
import onnxruntime as ort
import pyclipper
import torch
import yaml
from esp_ppq import TorchExecutor
from esp_ppq.utils.round import ppq_tensor_round

from export_esp_dl import BUILD, ROOT, SOURCE, TEST_IMAGES, build_variants, letterbox_bgr, normalize_bgr

sys.path.insert(0, str(TEST_IMAGES.parent))
from compare_thresholds import TFLiteYuNetDetector, candidates, letterbox, nms_numpy

SIZE = 512
MODEL = BUILD / "detector_512.onnx"
OUTPUT = ROOT / "results_detection_512"
DB = yaml.safe_load((SOURCE / "inference.yml").read_text(encoding="utf-8"))["PostProcess"]


def yunet_boxes(detector, canvas):
    boxes, scores, _ = candidates(detector, canvas)
    selected = boxes[scores >= 0.25]
    keep = nms_numpy(selected, -np.arange(len(selected)), 0.35)[:256]
    return [np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]]) for x1, y1, x2, y2 in selected[keep]]


def box_score(prob, points):
    x, y, w, h = cv2.boundingRect(points)
    roi = prob[max(y, 0):y + h, max(x, 0):x + w]
    mask = np.zeros(roi.shape, dtype=np.uint8)
    local = points - (max(x, 0), max(y, 0))
    cv2.fillPoly(mask, [local.astype(np.int32)], 1)
    return cv2.mean(roi, mask=mask)[0]


def db_boxes(prob):
    bitmap = (prob > DB["thresh"]).astype(np.uint8)
    contours, _ = cv2.findContours(bitmap, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours[:DB["max_candidates"]]:
        rect = cv2.minAreaRect(contour)
        w, h = rect[1]
        if min(w, h) < 3:
            continue
        points = cv2.boxPoints(rect)
        if box_score(prob, points) < DB["box_thresh"]:
            continue
        distance = w * h * DB["unclip_ratio"] / (2 * (w + h))
        offset = pyclipper.PyclipperOffset()
        offset.AddPath(np.rint(points * 16).astype(np.int64).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        expanded = offset.Execute(distance * 16)
        if len(expanded) != 1:
            continue
        rect = cv2.minAreaRect(np.asarray(expanded[0], dtype=np.float32) / 16)
        if min(rect[1]) >= 5:
            boxes.append(cv2.boxPoints(rect))
    return boxes


def panel(image, title, boxes=None):
    if boxes is None:
        image = cv2.applyColorMap(np.rint(image.clip(0, 1) * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    else:
        image = image.copy()
        cv2.polylines(image, [np.rint(box).astype(np.int32) for box in boxes], True, (0, 0, 255), 1, cv2.LINE_AA)
        title += f" | {len(boxes)} caixas"
    image = cv2.resize(image, (640, 640))
    image = cv2.copyMakeBorder(image, 36, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(image, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return image


def compare(path, yunet, session, executor, config):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Imagem inválida: {path}")
    yunet_canvas, *_ = letterbox(image)
    baseline = yunet_boxes(yunet, yunet_canvas)
    canvas, (rows, cols) = letterbox_bgr(image, SIZE)
    tensor = normalize_bgr(canvas)[None]
    fp32 = session.run(None, {session.get_inputs()[0].name: tensor})[0][0, 0]
    inputs = torch.from_numpy(tensor)
    int8 = executor.forward(inputs)[0].detach().cpu().numpy()[0, 0]
    if fp32.shape != (SIZE, SIZE) or int8.shape != fp32.shape or not np.isfinite([fp32, int8]).all():
        raise ValueError(f"Mapas inválidos em {path.name}: {fp32.shape}, {int8.shape}")

    codes = ppq_tensor_round(inputs / config.scale, config.rounding) + config.offset
    clipped = ((codes < config.quant_min) | (codes > config.quant_max)).float()
    saturation = 100 * clipped.mean().item()
    content = 100 * clipped[:, :, rows, cols].mean().item()
    diff = np.abs(fp32 - int8)
    reference, simulated = db_boxes(fp32), db_boxes(int8)
    top = np.hstack([
        panel(yunet_canvas, "YuNet-N INT8 640", baseline),
        panel(canvas, "PP-OCRv6 FP32 512", reference),
        panel(canvas, "PP-OCRv6 W8A8 simulado 512", simulated),
    ])
    bottom = np.hstack([
        panel(diff, f"Erro absoluto | MAE {diff.mean():.5f} | max {diff.max():.4f}"),
        panel(fp32, "Probabilidade FP32 [0, 1]"),
        panel(int8, "Probabilidade W8A8 [0, 1]"),
    ])
    if not cv2.imwrite(str(OUTPUT / f"{path.stem}.png"), np.vstack([top, bottom])):
        raise OSError(f"Falha ao salvar painel de {path.name}")
    return len(baseline), len(reference), len(simulated), diff.mean(), diff.max(), saturation, content


def main():
    images = sorted(p for p in TEST_IMAGES.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if not images:
        raise ValueError(f"Nenhuma imagem em {TEST_IMAGES}")
    yunet = TFLiteYuNetDetector(ROOT / "weights" / "yunet_n_detector_int8.tflite")
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    graph = build_variants(MODEL, ROOT / "calibration", size=SIZE, variant="W8A8", export=False)["W8A8"]
    executor = TorchExecutor(graph=graph, device="cpu")
    config = next(iter(graph.inputs.values())).dest_op_configs[0]
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "results.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["imagem", "yunet", "fp32", "w8a8", "mae", "erro_max", "sat_total_pct", "sat_conteudo_pct"])
        print(f"{'Imagem':<24} YuNet FP32 W8A8      MAE      Max  Sat.total  Sat.conteúdo")
        for path in images:
            y, f, q, mae, peak, sat, content = compare(path, yunet, session, executor, config)
            writer.writerow([path.name, y, f, q, mae, peak, sat, content])
            print(f"{path.name:<24} {y:5} {f:4} {q:4} {mae:8.5f} {peak:8.5f} {sat:9.2f}% {content:11.2f}%")
    print(f"Resultados: {OUTPUT}")


if __name__ == "__main__":
    main()
