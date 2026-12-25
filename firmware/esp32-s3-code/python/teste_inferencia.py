import json
import math
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import requests

BASE_DIR = Path(__file__).resolve().parent
INPUT_IMAGE_DIR = Path(os.environ.get(
    "INPUT_IMAGE_DIR", BASE_DIR / "imgs",
))
OUTPUT_IMAGE_DIR = Path(os.environ.get(
    "OUTPUT_IMAGE_DIR", BASE_DIR / "results",
))
ESP32_IP = os.environ.get("ESP32_IP", "192.168.10.7")
BASE_URL = f"http://{ESP32_IP}"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def fnv1a32(data):
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return f"{value:08x}"


def infer_image(image_path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Não foi possível ler: {image_path}")
    resized = cv2.resize(image, (320, 320), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    payload = np.ascontiguousarray(rgb, dtype=np.uint8).tobytes()
    response = requests.post(
        f"{BASE_URL}/predict_bin",
        data=payload,
        headers={"Content-Type": "application/octet-stream"},
        timeout=(5, 300),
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
    print(json.dumps(result, indent=2, ensure_ascii=False))
    print(f"Inferência: {result['inference_us'] / 1_000_000:.6f} s")
    height, width = image.shape[:2]
    for detection in result["detections"]:
        x1 = int(round(detection["x1"] * width / 320))
        y1 = int(round(detection["y1"] * height / 320))
        x2 = int(round(detection["x2"] * width / 320))
        y2 = int(round(detection["y2"] * height / 320))
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 12)
        cv2.putText(image, f"{detection['score']:.3f}", (x1, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    output_path = OUTPUT_IMAGE_DIR / f"{image_path.stem}_detections_esp32.png"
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
        axis.set_title(f"{name}\n{detections} detecções")
        axis.axis("off")
    for axis in axes.flat[len(results):]:
        axis.axis("off")
    figure.suptitle("Resultados YuNet no ESP32-S3")
    figure.tight_layout()
    plt.show()


def main():
    response = requests.get(f"{BASE_URL}/status", timeout=10)
    response.raise_for_status()
    status = response.json()
    if not status.get("model_initialized"):
        raise RuntimeError("Modelo não inicializado no ESP32")
    if (status.get("input_shape") != [1, 320, 320, 3]
            or status.get("input_dtype") != "int8"
            or status.get("transport_dtype") != "uint8"
            or status.get("input_bytes") != 307200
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
