import argparse
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
BUILD = ROOT.parents[1] / "experimentos_esp_dl" / "indra_tiny" / "build"
MODELS = {
    "det-w8a8": "detector_512_esp32s3_w8a8",
    "det-w8a16": "detector_512_esp32s3_w8a16",
    "det-w16a16": "detector_512_esp32s3_w16a16",
    "rec-w16a16": "recognizer_640_esp32s3_w16a16",
}


def read_model(name):
    source = BUILD / f"{MODELS[name]}.espdl"
    info = source.with_suffix(".info")
    if not source.is_file() or not source.stat().st_size or not info.is_file():
        raise ValueError(f"Exportação incompleta em {BUILD}: {source.stem}")

    dtype = "INT8" if name == "det-w8a8" else "INT16"
    if name.startswith("det-"):
        shapes = {"x": "1x512x512x1", "raw": "1x256x256x3"}
    else:
        shapes = {"x": "1x1x96x640", "mask": "1x1x160", "logits": "1x160x1698"}
    metadata = info.read_text(encoding="utf-8")
    if name.startswith("rec-") and "group = 14," in metadata:
        raise ValueError("REC antigo com group=14. Refaça prepare_espdl.py e quantize_espdl.py.")
    for tensor, shape in shapes.items():
        match = re.search(rf"^%{tensor}\[([^\]]+)\].*$", metadata, re.MULTILINE)
        if not match or match[1] != f"{dtype}, {shape}":
            found = match[1] if match else "ausente"
            raise ValueError(f"{tensor}: esperado {dtype}, {shape}, encontrado {found}. Revise a exportação.")
        print(match[0])
    return source.read_bytes()


def vocabulary():
    meta = json.loads((BUILD.parent / "hf_data/meta.json").read_text(encoding="utf-8"))
    vocab = json.loads(meta["vocab"])
    tokens = [""] + vocab["chars"]
    if len(tokens) != 1698 or vocab["blank"] != 0 or (meta["rec_height"], meta["rec_window"]) != (32, 3):
        raise ValueError("Metadados REC incompatíveis")
    offsets = []
    data = bytearray()
    for token in tokens:
        offsets.append(len(data))
        data.extend(token.encode("utf-8") + b"\0")
    return struct.pack("<1698H", *offsets) + data


def page():
    import cv2
    import numpy as np
    from PIL import Image

    sys.path.insert(0, str(BUILD.parent))
    from evaluate_detection import IMAGES, letterbox

    with Image.open(IMAGES / "email.jpeg") as image:
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    return letterbox(gray, 512).tobytes()


def cached(name, model):
    path = DATA / f"{name}.bin"
    if not path.is_file() or (data := path.read_bytes())[:32] != hashlib.sha256(model).digest():
        raise ValueError(f"Refaça o teste isolado {name}-w16a16 --test para este modelo")
    return data[32:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=[*MODELS, "resident", "offline", "http"])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--test", action="store_true")
    group.add_argument("--trace", action="store_true", help="Comparar camadas do detector")
    args = parser.parse_args()
    name = args.model
    if (args.test and not name.endswith("w16a16")) or (args.trace and name != "det-w16a16"):
        parser.error("--test requer W16A16 isolado e --trace requer det-w16a16")

    DATA.mkdir(exist_ok=True)
    model = read_model(name if name in MODELS else "det-w16a16")
    second = extra = b""
    fixture = b""
    if name not in MODELS:
        second = read_model("rec-w16a16")
        if name == "resident":
            fixture = cached("det", model) + cached("rec", second)
        else:
            extra = vocabulary()
            if name == "offline":
                fixture = page()
    elif args.test or args.trace:
        from prepare_test import make_fixture

        kind = name.split("-")[0]
        fixture, extra = make_fixture(BUILD.parent, kind, args.trace)
        if kind == "rec":
            extra = vocabulary()
        (DATA / f"{kind}.bin").write_bytes(hashlib.sha256(model).digest() + fixture)
        name = "trace" if args.trace else "test"

    (DATA / "model.espdl").write_bytes(model)
    (DATA / "rec.espdl").write_bytes(second)
    (DATA / "test.bin").write_bytes(fixture)
    (DATA / "extra.bin").write_bytes(struct.pack("<16s", name.encode()) + extra)
    print(f"Modo {name} | modelos {len(model) + len(second)} B | entrada e referência {len(fixture)} B")


if __name__ == "__main__":
    main()
