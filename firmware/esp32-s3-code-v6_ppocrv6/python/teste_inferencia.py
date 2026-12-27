import argparse
import math
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import requests
from matplotlib.font_manager import findfont
from PIL import Image, ImageDraw, ImageFont

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGES = BASE_DIR.parents[1] / "esp32-s3-code-v5_ppocrv6" / "python" / "imgs"
INPUT_DIR = Path(os.environ.get("INPUT_IMAGE_DIR", DEFAULT_IMAGES))
OUTPUT_DIR = Path(os.environ.get("OUTPUT_IMAGE_DIR", BASE_DIR / "results_adaptive_lines"))
DATA = BASE_DIR.parent / "data"
SIZE = 512
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def fnv1a32(data):
    value = 2166136261
    for byte in data:
        value = ((value ^ byte) * 16777619) & 0xFFFFFFFF
    return f"{value:08x}"


def letterbox(image):
    h, w = image.shape[:2]
    scale = SIZE / max(w, h)
    rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
    left, top = (SIZE - rw) // 2, (SIZE - rh) // 2
    canvas = np.full((SIZE, SIZE, 3), 255, dtype=np.uint8)
    canvas[top:top + rh, left:left + rw] = cv2.resize(image, (rw, rh))
    return canvas, (left, top), (w / rw, h / rh)


def check_status(url):
    response = requests.get(f"{url}/status", timeout=10)
    response.raise_for_status()
    status = response.json()
    expected = {
        "model_initialized": True,
        "input_shape": [1, SIZE, SIZE, 3],
        "input_bytes": SIZE * SIZE * 3,
        "transport_dtype": "uint8",
        "transport_color": "RGB",
        "input_dtype": "int8",
        "input_color": "BGR",
        "input_scale": 1 / 64,
        "input_zero_point": 0,
        "recognizer_input_shape": [1, 48, 320, 3],
        "recognizer_input_dtype": "int16",
    }
    for key, value in expected.items():
        if status.get(key) != value:
            raise RuntimeError(f"Contrato incompatível em {key}: {status.get(key)!r}")
    print("ESP32-S3 | PP-OCRv6 DET 512×512 W8A8 | REC 48×320 W16A16")


def annotate(image, detections, offset, scale):
    h, w = image.shape[:2]
    font = ImageFont.truetype(findfont("DejaVu Sans"), max(14, w // 45))
    row = sum(font.getmetrics()) + 6
    regions = []
    previous_bottom = 0
    dense = False
    for index, det in enumerate(detections, 1):
        points = (np.asarray(det["points"]) - offset) * scale
        points = np.rint(points).clip((0, 0), (w - 1, h - 1)).astype(int)
        x, y = map(int, points.min(axis=0))
        label = f"{det['text']} ({det['score']:.2f})"
        dense |= y - previous_bottom < row or font.getlength(label) + 8 > w
        previous_bottom = int(points[:, 1].max())
        regions.append((points, x, y, f"L{index:02d}", label))

    margin = math.ceil(font.getlength("L000  ")) + 8 if dense else 0
    width = max([w] + [math.ceil(font.getlength(label)) + 8 for *_, label in regions])
    height = h + (len(regions) * row if dense else 0)
    canvas = Image.new("RGB", (width + margin, height), "white")
    canvas.paste(Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)), (margin, 0))
    draw = ImageDraw.Draw(canvas)
    for i, (points, x, y, line, label) in enumerate(regions):
        polygon = [(int(px) + margin, int(py)) for px, py in points]
        draw.line(polygon + [polygon[0]], fill="#e02030", width=2)
        if dense:
            draw.text((x + margin - 4, int(points[:, 1].mean())), line, font=font,
                      anchor="rm", fill="#b01020", stroke_width=1, stroke_fill="white")
            x, y = 4, h + (i + 1) * row
            label = f"{line}  {label}"
        else:
            x = min(x, w - math.ceil(font.getlength(label)) - 8) + 4
        draw.text((x, y - row // 2), label, font=font, anchor="lm",
                  fill="#006735", stroke_width=2, stroke_fill="white")
    return canvas


def show_results(results):
    columns = math.ceil(math.sqrt(len(results)))
    rows = math.ceil(len(results) / columns)
    figure, axes = plt.subplots(rows, columns, figsize=(6 * columns, 4 * rows), squeeze=False)
    for axis in axes.flat:
        axis.axis("off")
    for axis, (name, image, result) in zip(axes.flat, results):
        axis.imshow(image)
        axis.set_title(f"{name} · {result['num_detections']} linhas · {result['num_crops']} recortes")
    figure.suptitle("OCR-Wolosky no ESP32-S3 · PP-OCRv6")
    figure.tight_layout()
    figure.savefig(OUTPUT_DIR / "resumo_ocr.png", dpi=150)
    plt.show()


def infer_image(url, path):
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Imagem inválida: {path}")
    canvas, offset, scale = letterbox(image)
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB).tobytes()
    print(f"\nImagem: {path.name}", flush=True)
    response = requests.post(f"{url}/predict_bin", data=rgb,
                             headers={"Content-Type": "application/octet-stream"}, timeout=(5, 600))
    if not response.ok:
        raise RuntimeError(f"HTTP {response.status_code}: {response.text}")
    result = response.json()
    if not result.get("success"):
        raise RuntimeError(result.get("error_message", "Falha na inferência"))
    normalized = (canvas.astype(np.float32) / 255.0 - MEAN) / STD
    tensor = np.floor(normalized * 64 + 0.5).clip(-128, 127).astype(np.int8)
    if fnv1a32(tensor.tobytes()) != result["input_fnv1a"]:
        raise RuntimeError("Hash do tensor de entrada diferente entre PC e ESP32-S3")
    if result["num_detections"] != len(result["detections"]):
        raise RuntimeError("Contagem de detecções inconsistente")

    if "num_crops" not in result:
        raise RuntimeError("Atualize o firmware da v6 para testar a divisão adaptativa")
    if result["num_crops"] != sum(det["crops"] for det in result["detections"]):
        raise RuntimeError("Contagem de recortes inconsistente")
    print(f"{result['num_detections']} linhas | {result['num_crops']} recortes | "
          f"RX {result['receive_us'] / 1e6:.3f} s | DET {result['detector_inference_us'] / 1e6:.3f} s | "
          f"REC {result['recognizer_inference_us'] / 1e6:.3f} s | OCR {result['total_processing_us'] / 1e6:.3f} s")
    print(f"Mapa {result['map_fnv1a']} | PSRAM livre/mín. {result['psram_free']}/{result['psram_min']} B | "
          f"maior bloco {result['largest_psram_block']} B | SRAM mín. {result['internal_min']} B")
    reference = DATA / "expected.bin"
    original = DATA / "email.rgb"
    if reference.is_file() and original.is_file() and path.name == "email.jpeg" and original.read_bytes() == rgb:
        matches = fnv1a32(reference.read_bytes()) == result["map_fnv1a"]
        print("Hash do mapa vs. referência offline:", "OK" if matches else "DIVERGENTE")

    for index, det in enumerate(result["detections"], 1):
        print(f"  L{index:02d} [{det['crops']}×]: {det['text']}")
    output = OUTPUT_DIR / f"{path.stem}_ocr_esp32.png"
    annotated = annotate(image, result["detections"], offset, scale)
    annotated.save(output)
    print(f"Resultado: {output}")
    return path.name, annotated, result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ip", default=os.environ.get("ESP32_IP"), help="IP exibido na serial")
    parser.add_argument("images", nargs="*", type=Path, help="Arquivos específicos em vez da pasta inteira")
    args = parser.parse_args()
    if not args.ip:
        parser.error("Informe --ip ou defina ESP32_IP")
    paths = args.images or sorted(p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
    if not paths:
        parser.error(f"Nenhuma imagem em {INPUT_DIR}")
    url = f"http://{args.ip}"
    check_status(url)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    results = [infer_image(url, path) for path in paths]
    lines = sum(r["num_detections"] for _, _, r in results)
    crops = sum(r["num_crops"] for _, _, r in results)
    elapsed = sum(r["total_processing_us"] for _, _, r in results)
    print(f"Total | {len(results)} imagens | {lines} linhas | {crops} recortes | OCR {elapsed / 1e6:.3f} s", flush=True)
    show_results(results)


if __name__ == "__main__":
    main()
