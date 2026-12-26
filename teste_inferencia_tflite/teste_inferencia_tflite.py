"""Inferência OCR ponta a ponta em TFLite (YuNet-N + MobileNetV2 CTC).

Por padrão executa os modelos **full INT8** (`--precision int8`), incluindo uma
auditoria automática dos tensores internos para confirmar compatibilidade com
embarcados (ex.: ESP32-S3 / TFLite Micro).

Uso:
    python teste_inferencia_tflite.py
    python teste_inferencia_tflite.py --precision fp32
    python teste_inferencia_tflite.py --images ../teste_inferencia_torch/texto/eng_frase.jpg
"""

import argparse
import json
import math
import time
from itertools import groupby
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image, PngImagePlugin

PngImagePlugin.MAX_TEXT_CHUNK = 4 * 1024 * 1024

STRIDES = (8, 16, 32)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def create_interpreter(model_path, num_threads=4):
    """Carrega o interpretador TFLite (LiteRT, tflite-runtime ou TensorFlow)."""
    interpreter_cls = None
    try:
        from ai_edge_litert.interpreter import Interpreter as interpreter_cls
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter as interpreter_cls
        except ImportError:
            try:
                import tensorflow as tf
                interpreter_cls = tf.lite.Interpreter
            except ImportError as exc:
                raise ImportError(
                    "Nenhum runtime TFLite encontrado. Instale `tensorflow`, `ai-edge-litert` ou `tflite-runtime`."
                ) from exc

    interpreter = interpreter_cls(model_path=str(model_path), num_threads=num_threads)
    interpreter.allocate_tensors()
    return interpreter


def inspect_tflite_model(model_path, interpreter):
    """Audita tamanho, I/O e confirma se o grafo é 100% Full INT8 (zero tensores float)."""
    model_path = Path(model_path)
    size_kib = model_path.stat().st_size / 1024.0
    tensor_details = interpreter.get_tensor_details()
    float_tensors = [
        d["name"] for d in tensor_details if np.issubdtype(d["dtype"], np.floating)
    ]
    in_det = interpreter.get_input_details()[0]
    out_dets = interpreter.get_output_details()
    is_full_int8 = (
        len(float_tensors) == 0
        and in_det["dtype"] == np.int8
        and all(d["dtype"] == np.int8 for d in out_dets)
    )
    print(
        f"[TFLite] {model_path.name}: {size_kib:.1f} KiB | "
        f"in={tuple(int(x) for x in in_det['shape'])} ({np.dtype(in_det['dtype'])}) | "
        f"outs={len(out_dets)} ({np.dtype(out_dets[0]['dtype'])}) | "
        f"tensores float={len(float_tensors)} | Full INT8={'SIM' if is_full_int8 else 'NÃO'}"
    )
    return is_full_int8


def quantize_input(array_fp32, detail):
    dtype = detail["dtype"]
    if np.issubdtype(dtype, np.integer):
        scale, zero_point = detail["quantization"]
        limits = np.iinfo(dtype)
        q = np.clip(np.rint(array_fp32 / scale + zero_point), limits.min, limits.max)
        return q.astype(dtype)
    return array_fp32.astype(dtype)


def dequantize_output(array, detail):
    values = array.astype(np.float32)
    if np.issubdtype(detail["dtype"], np.integer):
        scale, zero_point = detail["quantization"]
        values = (values - zero_point) * scale
    return values


def sigmoid(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def make_grid_priors(feature_shapes, strides=STRIDES):
    priors = []
    for (height, width), stride in zip(feature_shapes, strides):
        ys, xs = np.meshgrid(np.arange(height), np.arange(width), indexing="ij")
        centers = np.stack((xs, ys), axis=-1).reshape(-1, 2).astype(np.float32) * stride
        stride_col = np.full((centers.shape[0], 2), float(stride), dtype=np.float32)
        priors.append(np.concatenate((centers, stride_col), axis=1))
    return np.concatenate(priors, axis=0)


def decode_yunet_boxes(bbox_preds, priors, img_w, img_h):
    centers = bbox_preds[:, :2] * priors[:, 2:] + priors[:, :2]
    half_sizes = np.exp(np.clip(bbox_preds[:, 2:], -20.0, 20.0)) * priors[:, 2:] * 0.5
    boxes = np.concatenate((centers - half_sizes, centers + half_sizes), axis=-1)
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(img_w))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(img_h))
    return boxes


def nms_numpy(boxes, scores, iou_threshold):
    if len(boxes) == 0:
        return np.empty((0,), dtype=np.int64)
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[order[1:]] - inter
        iou = np.where(union > 0.0, inter / union, 0.0)
        order = order[1:][iou <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


class TFLiteYuNetDetector:
    def __init__(self, model_path, num_threads=4):
        self.interpreter = create_interpreter(model_path, num_threads=num_threads)
        inspect_tflite_model(model_path, self.interpreter)
        self.runner = self.interpreter.get_signature_runner()
        self.in_detail = self.runner.get_input_details()["images"]
        self.out_details = self.runner.get_output_details()
        _, self.img_h, self.img_w, _ = (int(x) for x in self.in_detail["shape"])

    def detect(self, image, score_threshold=0.25, nms_iou_threshold=0.45, pre_nms_topk=10000):
        resized = image.resize((self.img_w, self.img_h), Image.Resampling.BILINEAR)
        x = (np.asarray(resized, dtype=np.float32) / 255.0)[None]
        raw = self.runner(images=quantize_input(x, self.in_detail))

        feature_shapes = []
        cls_list, bbox_list, obj_list = [], [], []
        for stride in STRIDES:
            cls_t = dequantize_output(raw[f"cls_{stride}"], self.out_details[f"cls_{stride}"])[0]
            bbox_t = dequantize_output(raw[f"bbox_{stride}"], self.out_details[f"bbox_{stride}"])[0]
            obj_t = dequantize_output(raw[f"obj_{stride}"], self.out_details[f"obj_{stride}"])[0]
            feature_shapes.append(cls_t.shape[:2])
            cls_list.append(cls_t.reshape(-1, cls_t.shape[-1]))
            bbox_list.append(bbox_t.reshape(-1, 4))
            obj_list.append(obj_t.reshape(-1))

        flat_cls = np.concatenate(cls_list, axis=0)
        flat_bbox = np.concatenate(bbox_list, axis=0)
        flat_obj = np.concatenate(obj_list, axis=0)

        scores = sigmoid(flat_cls).max(axis=1) * sigmoid(flat_obj)
        keep_mask = scores >= score_threshold
        if not np.any(keep_mask):
            return []

        priors = make_grid_priors(feature_shapes, STRIDES)
        boxes = decode_yunet_boxes(flat_bbox[keep_mask], priors[keep_mask], self.img_w, self.img_h)
        scores = scores[keep_mask]

        if pre_nms_topk > 0 and len(scores) > pre_nms_topk:
            top_idx = np.argpartition(scores, -pre_nms_topk)[-pre_nms_topk:]
            boxes, scores = boxes[top_idx], scores[top_idx]

        keep_idx = nms_numpy(boxes, scores, nms_iou_threshold)
        boxes, scores = boxes[keep_idx], scores[keep_idx]

        scale_x = image.width / self.img_w
        scale_y = image.height / self.img_h
        detections = []
        for (x1, y1, x2, y2), score in zip(boxes, scores):
            left = max(0, min(image.width - 1, math.floor(x1 * scale_x)))
            top = max(0, min(image.height - 1, math.floor(y1 * scale_y)))
            right = max(left + 1, min(image.width, math.ceil(x2 * scale_x)))
            bottom = max(top + 1, min(image.height, math.ceil(y2 * scale_y)))
            detections.append({"box": (left, top, right, bottom), "score": float(score)})
        return detections


class TFLiteWordRecognizer:
    def __init__(self, model_path, config_path, num_threads=4):
        self.cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
        self.index_to_char = self.cfg["index_to_char"]
        self.blank_index = self.cfg["blank_index"]
        self.img_h = self.cfg["image_height"]
        self.min_w = self.cfg["min_width"]
        self.max_w = self.cfg["max_width"]
        self.mean = np.asarray(self.cfg["normalize_mean"], dtype=np.float32)
        self.std = np.asarray(self.cfg["normalize_std"], dtype=np.float32)

        self.interpreter = create_interpreter(model_path, num_threads=num_threads)
        inspect_tflite_model(model_path, self.interpreter)
        self.runner = self.interpreter.get_signature_runner()
        self.in_detail = self.runner.get_input_details()["images"]
        self.out_detail = self.runner.get_output_details()["logits"]

    def prepare_word(self, crop):
        if crop.mode != "RGB":
            crop = crop.convert("RGB")
        scale = min(self.img_h / crop.height, self.max_w / crop.width)
        rw = max(1, round(crop.width * scale))
        rh = max(1, round(crop.height * scale))
        resized = crop.resize((rw, rh), Image.Resampling.BILINEAR)
        canvas = np.full((self.img_h, max(self.min_w, rw), 3), 255, dtype=np.uint8)
        y_offset = (self.img_h - rh) // 2
        canvas[y_offset:y_offset + rh, :rw] = np.asarray(resized, dtype=np.uint8)
        return (canvas.astype(np.float32) / 255.0 - self.mean) / self.std

    def recognize(self, crop):
        x = self.prepare_word(crop)[None]
        logits = dequantize_output(
            self.runner(images=quantize_input(x, self.in_detail))["logits"],
            self.out_detail,
        )[0]
        tokens = logits.argmax(axis=-1).tolist()
        return "".join(
            self.index_to_char[t] for t, _ in groupby(tokens) if t != self.blank_index
        )


def order_predictions(predictions):
    """Agrupa palavras detectadas por linhas de leitura e ordena da esquerda para a direita."""
    lines = []
    for pred in sorted(predictions, key=lambda item: (item["box"][1] + item["box"][3]) / 2):
        _, top, _, bottom = pred["box"]
        center = (top + bottom) / 2
        height = bottom - top
        candidates = []
        for line in lines:
            distance = abs(center - line["center"])
            tolerance = 0.5 * min(height, line["height"])
            if distance <= tolerance:
                candidates.append((distance, line))
        if candidates:
            line = min(candidates, key=lambda item: item[0])[1]
            line["words"].append(pred)
            line["center"] = median((w["box"][1] + w["box"][3]) / 2 for w in line["words"])
            line["height"] = median(w["box"][3] - w["box"][1] for w in line["words"])
        else:
            lines.append({"center": center, "height": height, "words": [pred]})

    lines.sort(key=lambda line: line["center"])
    ordered_lines = []
    for line in lines:
        line["words"].sort(key=lambda w: w["box"][0])
        ordered_lines.append(line["words"])
    return ordered_lines


def save_visualization(image, ordered_lines, output_path):
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.imshow(image)
    idx = 1
    for words in ordered_lines:
        for pred in words:
            left, top, right, bottom = pred["box"]
            ax.add_patch(
                Rectangle(
                    (left, top), right - left, bottom - top,
                    fill=False, edgecolor="red", linewidth=1.5,
                )
            )
            ax.text(
                left, max(0, top - 2), f"{idx}: {pred['text']}",
                fontsize=8, color="yellow",
                bbox={"facecolor": "black", "alpha": 0.65, "pad": 1.5, "edgecolor": "none"},
            )
            idx += 1
    ax.axis("off")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def resolve_image_paths(images_arg, base_dir):
    if images_arg is not None:
        target = Path(images_arg)
    elif (base_dir / "texto").is_dir():
        target = base_dir / "texto"
    else:
        target = base_dir.parent / "teste_inferencia_torch" / "texto"

    if target.is_file():
        return [target]
    if target.is_dir():
        paths = sorted(
            p for p in target.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        if paths:
            return paths
    raise FileNotFoundError(f"Nenhuma imagem encontrada em: {target}")


def main():
    parser = argparse.ArgumentParser(description="Inferência OCR em TFLite (INT8 / FP32).")
    parser.add_argument("--precision", choices=("int8", "fp32"), default="int8", help="Precisão TFLite (padrão: int8).")
    parser.add_argument("--images", type=str, default=None, help="Arquivo de imagem ou pasta de imagens.")
    parser.add_argument("--recognizer", type=str, default=None, help="Caminho opcional do reconhecedor .tflite.")
    parser.add_argument("--config", type=str, default=None, help="Caminho opcional do ocr_config.json.")
    parser.add_argument("--score-threshold", type=float, default=0.25, help="Limiar de confiança do detector.")
    parser.add_argument("--nms-iou", type=float, default=0.45, help="Limiar IoU do NMS.")
    parser.add_argument("--threads", type=int, default=4, help="Threads de CPU do interpretador TFLite.")
    parser.add_argument("--no-save", action="store_true", help="Não salvar imagens anotadas em outputs/.")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    weights_dir = base_dir / "weights"
    detector_path = weights_dir / f"yunet_n_detector_{args.precision}.tflite"
    recognizer_path = Path(args.recognizer) if args.recognizer else weights_dir / f"ocr_recognizer_{args.precision}.tflite"
    config_path = Path(args.config) if args.config else weights_dir / "ocr_config.json"

    detector = TFLiteYuNetDetector(detector_path, num_threads=args.threads)
    recognizer = TFLiteWordRecognizer(recognizer_path, config_path, num_threads=args.threads)
    image_paths = resolve_image_paths(args.images, base_dir)

    print(f"\nProcessando {len(image_paths)} imagem(ns) em TFLite {args.precision.upper()}...")
    for image_path in image_paths:
        with Image.open(image_path) as src:
            image = src.convert("RGB")

        t0 = time.perf_counter()
        detections = detector.detect(
            image,
            score_threshold=args.score_threshold,
            nms_iou_threshold=args.nms_iou,
        )
        t_det = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        predictions = []
        for det in detections:
            crop = image.crop(det["box"])
            text = recognizer.recognize(crop)
            predictions.append({**det, "text": text})
        t_rec = (time.perf_counter() - t1) * 1000.0

        ordered_lines = order_predictions(predictions)
        print(
            f"\n=== {image_path.name} ({len(predictions)} palavras | "
            f"det={t_det:.1f} ms | rec={t_rec:.1f} ms | total={t_det + t_rec:.1f} ms) ==="
        )
        for line_idx, words in enumerate(ordered_lines, start=1):
            line_text = " ".join(w["text"] for w in words if w["text"])
            print(f"  L{line_idx:02d}: {line_text}")

        if not args.no_save:
            out_path = base_dir / "outputs" / args.precision / f"{image_path.stem}_ocr.png"
            save_visualization(image, ordered_lines, out_path)
            print(f"  -> Salvo em: {out_path}")


if __name__ == "__main__":
    main()
