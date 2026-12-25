"""Valida a paridade entre Keras (BF16 / FP32) e TFLite (FP32 / INT8) sem rodar o treino.

Uso:
    python check_tflite_parity.py
    python check_tflite_parity.py --num-samples 128 --dataset-root /caminho/para/textocr_official_facebook
"""

import argparse
import json
import math
from itertools import groupby
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image
from rapidfuzz.distance import Levenshtein


def resized_size(width, height, img_height, max_width):
    scale = min(img_height / height, max_width / width)
    return max(1, round(width * scale)), max(1, round(height * scale))


def ctc_input_length(width, output_stride):
    return math.ceil(width / output_stride)


def prepare_image(image, cfg):
    if image.mode != "RGB":
        image = image.convert("RGB")
    img_height = cfg["image_height"]
    min_width = cfg["min_width"]
    max_width = cfg["max_width"]
    width, height = resized_size(*image.size, img_height, max_width)
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    canvas = np.full((img_height, max(min_width, width), 3), 255, dtype=np.uint8)
    y_offset = (img_height - height) // 2
    canvas[y_offset:y_offset + height, :width] = np.asarray(image, dtype=np.uint8)
    array = canvas.astype(np.float32) / 255.0
    mean = np.asarray(cfg["normalize_mean"], dtype=np.float32)
    std = np.asarray(cfg["normalize_std"], dtype=np.float32)
    return (array - mean) / std


def load_val_samples(dataset_root, cfg, num_samples):
    index_to_char = cfg["index_to_char"]
    unknown_index = cfg["unknown_index"]
    char_to_index = {c: i for i, c in enumerate(index_to_char) if i >= 2}
    max_len = ctc_input_length(cfg["max_width"], cfg["output_stride"])

    with (dataset_root / "TextOCR_0.1_val.json").open(encoding="utf-8") as f:
        data = json.load(f)

    image_paths = {
        image_id: dataset_root / "train_images" / Path(info["file_name"]).name
        for image_id, info in data["imgs"].items()
    }

    images, encoded, texts = [], [], []
    for ann in data["anns"].values():
        if len(images) >= num_samples:
            break
        text = ann["utf8_string"]
        if not text.strip() or text == ".":
            continue
        info = data["imgs"][ann["image_id"]]
        x, y, w, h = ann["bbox"]
        left, top = max(0, math.floor(x)), max(0, math.floor(y))
        right, bottom = min(info["width"], math.ceil(x + w)), min(info["height"], math.ceil(y + h))
        if right <= left or bottom <= top:
            continue
        tokens = [char_to_index.get(c, unknown_index) for c in text]
        required = len(tokens) + sum(a == b for a, b in zip(tokens, tokens[1:]))
        if required > max_len:
            continue
        with Image.open(image_paths[ann["image_id"]]) as img:
            images.append(prepare_image(img.crop((left, top, right, bottom)), cfg))
        encoded.append(tokens)
        texts.append(text)

    batch_size = len(images)
    targets = np.zeros((batch_size, max_len), dtype=np.int32)
    target_lengths = np.empty(batch_size, dtype=np.int32)
    for i, tokens in enumerate(encoded):
        target_lengths[i] = len(tokens)
        targets[i, :len(tokens)] = tokens
    input_lengths = np.full(batch_size, max_len, dtype=np.int32)
    return (
        np.stack(images).astype(np.float32),
        targets,
        input_lengths,
        target_lengths,
        texts,
    )


def build_model(cfg, policy_name):
    prev_policy = tf.keras.mixed_precision.global_policy()
    tf.keras.mixed_precision.set_global_policy(policy_name)
    try:
        img_height = cfg["image_height"]
        max_width = cfg["max_width"]
        head_channels = cfg["head_channels"]
        vocab_size = len(cfg["index_to_char"])

        backbone = tf.keras.applications.MobileNetV2(
            input_shape=(img_height, max_width, 3),
            alpha=1.0,
            include_top=False,
            weights=None,
            pooling=None,
        )
        sequence_input = tf.keras.Input((backbone.output_shape[2], backbone.output_shape[-1]))
        seq = sequence_input
        for index, (filters, kernel_size) in enumerate(
            ((head_channels, 1), (head_channels, 3), (vocab_size, 1))
        ):
            kwargs = {"dtype": "float32"} if index == 2 else {}
            seq = tf.keras.layers.Conv1D(
                filters, kernel_size, padding="same", name=f"head_conv_{index}", **kwargs
            )(seq)
            if index < 2:
                seq = tf.keras.layers.ReLU()(seq)
            if index == 1:
                seq = tf.keras.layers.Dropout(0.1)(seq)
        head = tf.keras.Model(sequence_input, seq, name="recognition_head")

        inp = tf.keras.Input((img_height, max_width, 3), name="images")
        features = backbone(inp)
        reduced = tf.keras.layers.Lambda(lambda v: tf.reduce_mean(v, axis=1), name="mean_height")(features)
        return tf.keras.Model(inp, head(reduced), name="word_recognizer")
    finally:
        tf.keras.mixed_precision.set_global_policy(prev_policy)


def run_tflite(model_path, images):
    interpreter = tf.lite.Interpreter(model_path=str(model_path))
    interpreter.allocate_tensors()
    runner = interpreter.get_signature_runner()
    in_det = runner.get_input_details()["images"]
    out_det = runner.get_output_details()["logits"]
    in_dtype = in_det["dtype"]
    out_dtype = out_det["dtype"]

    outputs = []
    for image in images:
        x = image[None].astype(np.float32)
        if np.issubdtype(in_dtype, np.integer):
            scale, zp = in_det["quantization"]
            lim = np.iinfo(in_dtype)
            x = np.clip(np.rint(x / scale + zp), lim.min, lim.max)
        y = runner(images=x.astype(in_dtype))["logits"].astype(np.float32)
        if np.issubdtype(out_dtype, np.integer):
            scale, zp = out_det["quantization"]
            y = (y - zp) * scale
        outputs.append(y)
    return np.concatenate(outputs, axis=0)


def eval_logits(logits, targets, input_lengths, target_lengths, texts, cfg):
    logits_tf = tf.convert_to_tensor(logits, dtype=tf.float32)
    losses = tf.nn.ctc_loss(
        labels=targets,
        logits=logits_tf,
        label_length=target_lengths,
        logit_length=input_lengths,
        logits_time_major=False,
        blank_index=cfg["blank_index"],
    )
    loss = float(tf.reduce_mean(losses / tf.cast(target_lengths, tf.float32)).numpy())

    index_to_char = cfg["index_to_char"]
    blank_index = cfg["blank_index"]
    pred_ids = np.asarray(logits).argmax(axis=-1)
    edits = chars = correct = 0
    for seq, length, ref in zip(pred_ids, input_lengths, texts):
        pred = "".join(index_to_char[t] for t, _ in groupby(seq[:int(length)]) if t != blank_index)
        edits += Levenshtein.distance(ref, pred)
        chars += len(ref)
        correct += pred == ref
    return loss, edits / max(chars, 1), correct / max(len(texts), 1)


def resolve_dataset_root(cli_root, cfg, exp_dir):
    candidates = []
    if cli_root:
        candidates.append(Path(cli_root))
    cfg_root = cfg.get("dataset_info", {}).get("root")
    if cfg_root:
        candidates.append(Path(cfg_root))
    candidates.append(exp_dir.parent.parent / "dataset-text-ocr" / "textocr_official_facebook")
    for path in candidates:
        if (path / "TextOCR_0.1_val.json").is_file():
            return path
    raise FileNotFoundError(f"TextOCR não encontrado. Tentados: {[str(p) for p in candidates]}")


def main():
    parser = argparse.ArgumentParser(description="Verifica paridade entre Keras (BF16/FP32) e TFLite (FP32/INT8).")
    parser.add_argument("--num-samples", type=int, default=64, help="Número de recortes de validação (padrão: 64).")
    parser.add_argument("--dataset-root", type=str, default=None, help="Caminho opcional do TextOCR.")
    args = parser.parse_args()

    for gpu in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(gpu, True)

    exp_dir = Path(__file__).resolve().parent.parent
    weights_dir = exp_dir / "weights"
    cfg = json.loads((weights_dir / "ocr_config.json").read_text(encoding="utf-8"))
    weights_path = weights_dir / "best_ocr.weights.h5"
    fp32_path = weights_dir / "ocr_recognizer_fp32.tflite"
    int8_path = weights_dir / "ocr_recognizer_int8.tflite"

    dataset_root = resolve_dataset_root(args.dataset_root, cfg, exp_dir)
    print(f"Dataset: {dataset_root}")
    print(f"Carregando {args.num_samples} recortes da validação...")
    images, targets, input_lengths, target_lengths, texts = load_val_samples(
        dataset_root, cfg, args.num_samples
    )

    results = {}

    if tf.config.list_physical_devices("GPU"):
        model_bf16 = build_model(cfg, "mixed_bfloat16")
        model_bf16.load_weights(weights_path)
        results["Keras BF16"] = tf.cast(model_bf16(images, training=False), tf.float32).numpy()
    else:
        print("Aviso: nenhuma GPU detectada — pulando avaliação Keras BF16.")

    model_fp32 = build_model(cfg, "float32")
    model_fp32.load_weights(weights_path)
    results["Keras FP32"] = model_fp32(images, training=False).numpy()

    if fp32_path.is_file():
        results["TFLite FP32"] = run_tflite(fp32_path, images)
    if int8_path.is_file():
        results["TFLite INT8"] = run_tflite(int8_path, images)

    print(f"\n{'Modelo':<16} {'Loss':>10} {'CER':>10} {'Acerto exato':>14}")
    print("-" * 54)
    for name, logits in results.items():
        loss, cer, acc = eval_logits(logits, targets, input_lengths, target_lengths, texts, cfg)
        print(f"{name:<16} {loss:>10.4f} {cer:>10.2%} {acc:>14.2%}")

    print("\nDiferença nos logits (max / mean abs):")
    pairs = [
        ("Keras BF16", "Keras FP32"),
        ("Keras FP32", "TFLite FP32"),
        ("TFLite FP32", "TFLite INT8"),
    ]
    for a, b in pairs:
        if a in results and b in results:
            diff = np.abs(results[a] - results[b])
            print(f"  {a} vs {b}: max={diff.max():.6f} | mean={diff.mean():.6f}")


if __name__ == "__main__":
    main()
