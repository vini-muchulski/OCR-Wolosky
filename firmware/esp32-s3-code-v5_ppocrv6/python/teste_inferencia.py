import json
import math
import os
from pathlib import Path
from statistics import median

import cv2
import matplotlib.pyplot as plt
import numpy as np
import requests

BASE_DIR = Path(__file__).resolve().parent
INPUT_IMAGE_DIR = Path(os.environ.get("INPUT_IMAGE_DIR", BASE_DIR / "imgs"))
OUTPUT_IMAGE_DIR = Path(os.environ.get("OUTPUT_IMAGE_DIR", BASE_DIR / "results"))
ESP32_IP = os.environ.get("ESP32_IP", "192.168.10.7")
BASE_URL = f"http://{ESP32_IP}"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
INPUT_SIZE = 640
INPUT_BYTES = INPUT_SIZE * INPUT_SIZE * 3


def fnv1a32(data):
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return f"{value:08x}"


def order_predictions(detections):
    lines = []
    for det in sorted(detections, key=lambda item: (item["y1"] + item["y2"]) / 2):
        center = (det["y1"] + det["y2"]) / 2
        height = det["y2"] - det["y1"]
        candidates = []
        for line in lines:
            distance = abs(center - line["center"])
            tolerance = 0.5 * min(height, line["height"])
            if distance <= tolerance:
                candidates.append((distance, line))
        if candidates:
            line = min(candidates, key=lambda item: item[0])[1]
            line["words"].append(det)
            line["center"] = median((w["y1"] + w["y2"]) / 2 for w in line["words"])
            line["height"] = median(w["y2"] - w["y1"] for w in line["words"])
        else:
            lines.append({"center": center, "height": height, "words": [det]})
    lines.sort(key=lambda line: line["center"])
    ordered = []
    for line in lines:
        line["words"].sort(key=lambda w: w["x1"])
        ordered.append(line["words"])
    return ordered


def letterbox(image):
    height, width = image.shape[:2]
    scale = INPUT_SIZE / max(width, height)
    resized_w = max(1, round(width * scale))
    resized_h = max(1, round(height * scale))
    left = (INPUT_SIZE - resized_w) // 2
    top = (INPUT_SIZE - resized_h) // 2
    canvas = np.full((INPUT_SIZE, INPUT_SIZE, 3), 255, dtype=np.uint8)
    canvas[top:top + resized_h, left:left + resized_w] = cv2.resize(
        image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR
    )
    return canvas, left, top, resized_w, resized_h


def infer_image(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Não foi possível ler: {image_path}")
    canvas, left, top, resized_w, resized_h = letterbox(image)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    payload = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    response = requests.post(
        f"{BASE_URL}/predict_bin",
        data=payload,
        headers={"Content-Type": "application/octet-stream"},
        timeout=(5, 600),
    )
    response.raise_for_status()
    result = response.json()
    if not result.get("success"):
        raise RuntimeError(result.get("error_message", "Falha na inferência"))
    if result.get("input_fnv1a") != fnv1a32((rgb.astype(np.int16) - 128).astype(np.int8).tobytes()):
        raise RuntimeError("Hash de entrada diferente entre PC e ESP32")
    if result.get("num_detections") != len(result["detections"]):
        raise RuntimeError("Quantidade de detecções inconsistente")

    print(f"\nImagem: {image_path.name}")
    print(json.dumps({k: v for k, v in result.items() if k != "detections"}, indent=2, ensure_ascii=False))
    ordered_lines = order_predictions(result["detections"])
    for line_idx, words in enumerate(ordered_lines, start=1):
        line_text = " ".join(w.get("text", "") for w in words if w.get("text"))
        print(f"  L{line_idx:02d}: {line_text}")

    height, width = image.shape[:2]
    for det in result["detections"]:
        x1 = max(0, round((det["x1"] - left) * width / resized_w))
        y1 = max(0, round((det["y1"] - top) * height / resized_h))
        x2 = min(width - 1, round((det["x2"] - left) * width / resized_w))
        y2 = min(height - 1, round((det["y2"] - top) * height / resized_h))
        if x1 >= x2 or y1 >= y2:
            continue
        label = f"{det.get('text', '')} ({det['score']:.2f})"
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
        cv2.putText(
            image,
            label,
            (x1, max(15, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    output_path = OUTPUT_IMAGE_DIR / f"{image_path.stem}_ocr_esp32.png"
    if not cv2.imwrite(str(output_path), image):
        raise RuntimeError(f"Não foi possível salvar: {output_path}")
    print(f"Resultado: {output_path}")
    return image_path.name, image, result["num_detections"]


def show_results(results):
    columns = math.ceil(math.sqrt(len(results)))
    rows = math.ceil(len(results) / columns)
    figure, axes = plt.subplots(rows, columns, squeeze=False)
    for axis, (name, image, detections) in zip(axes.flat, results):
        axis.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        axis.set_title(f"{name}\n{detections} palavras")
        axis.axis("off")
    for axis in axes.flat[len(results):]:
        axis.axis("off")
    figure.suptitle("Resultados OCR-Wolosky no ESP32-S3")
    figure.tight_layout()
    plt.show()


def main():
    response = requests.get(f"{BASE_URL}/status", timeout=10)
    response.raise_for_status()
    status = response.json()
    if not status.get("model_initialized"):
        raise RuntimeError("Modelos não inicializados no ESP32")
    if (status.get("input_shape") != [1, INPUT_SIZE, INPUT_SIZE, 3]
            or status.get("input_dtype") != "int8"
            or status.get("transport_dtype") != "uint8"
            or status.get("input_bytes") != INPUT_BYTES
            or not math.isclose(status.get("input_scale", 0), 1 / 255, rel_tol=1e-6)
            or status.get("input_zero_point") != -128):
        raise RuntimeError("Contrato de entrada incompatível com este cliente")

    image_paths = sorted(
        path for path in INPUT_IMAGE_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise FileNotFoundError(f"Nenhuma imagem encontrada em: {INPUT_IMAGE_DIR}")

    OUTPUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    results = []
    for image_path in image_paths:
        results.append(infer_image(image_path))
    show_results(results)


if __name__ == "__main__":
    main()
