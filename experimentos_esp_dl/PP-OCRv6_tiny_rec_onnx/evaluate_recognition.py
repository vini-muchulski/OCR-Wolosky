import argparse
import json
import math
import random
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
from ai_edge_litert.interpreter import Interpreter
from esp_ppq import TorchExecutor
from PIL import Image
from rapidfuzz.distance import Levenshtein
from tqdm import tqdm

from export_esp_dl import BUILD, ROOT, SOURCE, build_variants, prepare_model, preprocess_bgr
from prepare_calibration import DATASET, SEED

WEIGHTS = ROOT / "weights"
SAMPLE_COUNT = 1000


def validation_samples(alphabet, time_steps):
    with (DATASET / "TextOCR_0.1_val.json").open(encoding="utf-8") as file:
        data = json.load(file)

    candidates = []
    for ann in data["anns"].values():
        text = ann["utf8_string"]
        if not text.strip() or text == "." or not alphabet.issuperset(text):
            continue
        if len(text) + sum(a == b for a, b in zip(text, text[1:])) > time_steps:
            continue

        image = data["imgs"][str(ann["image_id"])]
        x, y, w, h = ann["bbox"]
        left, top = max(0, math.floor(x)), max(0, math.floor(y))
        right = min(image["width"], math.ceil(x + w))
        bottom = min(image["height"], math.ceil(y + h))
        if right > left and bottom > top:
            candidates.append((image["file_name"], (left, top, right, bottom), text))

    return random.Random(SEED).sample(candidates, SAMPLE_COUNT)


def prepare_v4(crop, config, quantization):
    width, height = config["max_width"], config["image_height"]
    ratio = min(width / crop.width, height / crop.height)
    size = max(1, round(crop.width * ratio)), max(1, round(crop.height * ratio))
    canvas = Image.new("RGB", (width, height), "white")
    canvas.paste(crop.resize(size, Image.Resampling.BILINEAR), (0, (height - size[1]) // 2))
    pixels = np.asarray(canvas, dtype=np.float32) / 255.0
    mean = np.asarray(config["normalize_mean"], dtype=np.float32)
    std = np.asarray(config["normalize_std"], dtype=np.float32)
    scale, zero_point = quantization
    values = np.rint((pixels - mean) / std / scale + zero_point)
    return np.clip(values, -128, 127).astype(np.int8)[None]


def decode(logits, chars, blank=0):
    tokens = logits[0].argmax(-1).tolist()
    return "".join(chars[token] for token, _ in groupby(tokens) if token != blank)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true", help="Exportar os modelos antes da avaliação")
    args = parser.parse_args()
    model = prepare_model() if args.export else BUILD / "recognizer.onnx"

    config = json.loads((WEIGHTS / "ocr_config.json").read_text(encoding="utf-8"))
    v4_chars = config["index_to_char"]
    pp_chars = (BUILD / "ctc.txt").read_text(encoding="utf-8").splitlines()
    v4 = Interpreter(model_path=str(WEIGHTS / "ocr_recognizer_int8.tflite"), num_threads=1)
    v4.allocate_tensors()
    input_info = v4.get_input_details()[0]
    output_info = v4.get_output_details()[0]
    samples = validation_samples(set(v4_chars[2:]).intersection(pp_chars), output_info["shape"][1])

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    sessions = {
        name: ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        for name, path in (("ONNX FP32 original", SOURCE / "inference.onnx"), ("ONNX FP32 preparado", model))
    }
    graphs = build_variants(model, ROOT / "calibration", export=args.export)
    executors = {f"PPQ {name} simulado": TorchExecutor(graph=graph, device="cpu") for name, graph in graphs.items()}

    predictions = {name: [] for name in ("MobileNetV2 v4 INT8", *sessions, *executors)}
    for filename, box, _ in tqdm(samples, desc="TextOCR val"):
        with Image.open(DATASET / "train_images" / Path(filename).name) as image:
            crop = image.crop(box).convert("RGB")

        v4.set_tensor(input_info["index"], prepare_v4(crop, config, input_info["quantization"]))
        v4.invoke()
        logits = v4.get_tensor(output_info["index"])
        predictions["MobileNetV2 v4 INT8"].append(decode(logits, v4_chars, config["blank_index"]))

        tensor = preprocess_bgr(cv2.cvtColor(np.asarray(crop), cv2.COLOR_RGB2BGR))[None]
        for name, session in sessions.items():
            predictions[name].append(decode(session.run(None, {"x": tensor})[0], pp_chars))
        inputs = torch.from_numpy(tensor)
        for name, executor in executors.items():
            predictions[name].append(decode(executor.forward(inputs)[0], pp_chars))

    references = [text for _, _, text in samples]
    total_chars = sum(map(len, references))
    print(f"{'Modelo':<25} {'CER':>9} {'Acerto exato':>14}")
    for name, texts in predictions.items():
        edits = sum(Levenshtein.distance(a, b) for a, b in zip(references, texts))
        correct = sum(a == b for a, b in zip(references, texts))
        print(f"{name:<25} {edits / total_chars:>9.2%} {correct / len(samples):>14.2%}")


if __name__ == "__main__":
    main()
