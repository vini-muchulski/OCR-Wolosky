import re
import struct
import sys

import cv2
import numpy as np
import torch
from esp_ppq import TorchExecutor
from esp_ppq.quantization.qfunction.linear import PPQLinearQuant_toInt
from indra_ocr import OrtOCR
from indra_ocr.det_post import page_to_input
from PIL import Image


def encode(tensor, config, exponent):
    if config.num_of_bits != 16 or config.scale.item() != 2**exponent or config.offset.item() != 0:
        raise ValueError(f"Esperado INT16 com expoente {exponent} e zero point 0")
    if not torch.isfinite(tensor).all():
        raise ValueError("Tensor com valores não finitos")
    return PPQLinearQuant_toInt(tensor, config)


def trace_reference(experiment, runner, graph, inputs, model):
    stem = "detector_512" if model == "det" else "recognizer_640"
    info = (experiment / "build" / f"{stem}_esp32s3_w16a16.info").read_text(encoding="utf-8")
    layers = re.findall(r"^%(\w+)\[INT16, ([0-9x]+)\], exponents: \[(-?\d+)\]", info, re.MULTILINE)
    records = bytearray()
    names = ("_dc _dd _de _15f _165 _166 _f7 _109 _119 _12e _12f _144 _145 _15a "
             "_15b _15d _16b _16c _16f _170").split()
    if model == "rec":
        names = ("_163 _16c _170 _181 _16b _19e _19f bn_scaled _1c5 _1c7 _1c8 gc0_x0 gc0_y0 _1ca _1cc _282 "
                 "_29a _2ae _2e0 _2ee _30c _338 _346 _355 _359 _362").split()
    selected = {n: (s, int(e)) for n, s, e in layers if n in graph.variables and n in names}
    probes = [n for n in names if n in selected]
    if not probes:
        raise ValueError("Não há tensores comuns entre o grafo PPQ e o .info")
    outputs = runner.forward(inputs, output_names=probes)
    for name, tensor in zip(probes, outputs):
        shape, exponent = selected[name]
        shape = tuple(map(int, shape.split("x")))
        if tensor.ndim == 4 and tuple(tensor.shape) != shape:
            tensor = tensor.permute(0, 2, 3, 1)
        if tensor.ndim == 3 and tuple(tensor.shape) != shape:
            tensor = tensor.transpose(1, 2)
        if tuple(tensor.shape) != shape:
            print(f"Sonda ignorada {name}: ESP-PPQ {tensor.shape}, ESP-DL {shape}")
            continue
        values = tensor.flatten()
        indices = (torch.arange(512) * 7919 + 17) % values.numel()
        sample = (values[indices] / 2**exponent).round().clamp(-32768, 32767).short()
        records.extend(struct.pack("<16sii", name.encode(), exponent, values.numel()))
        records.extend(sample.numpy().astype("<i2", copy=False).tobytes())
        print(f"{model.upper()} | {name} {shape} exp={exponent}")
    if not records:
        raise ValueError("Nenhuma sonda com dimensões compatíveis")
    return records


def make_fixture(experiment, model, trace):
    sys.path.insert(0, str(experiment))
    from evaluate_detection import IMAGES, decode_ctc, letterbox, recognition_inputs
    from quantize_espdl import quantize
    from validate_onnx import boxes_from_map, recognition_mask

    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    with Image.open(IMAGES / "email.jpeg") as image:
        gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
    gray = letterbox(gray, 512)
    feed = {"x": page_to_input(gray, 512)[0][None, None]}
    if model == "rec":
        ocr = OrtOCR(experiment / "hf_data", threads=1, adaptive=False, rec_int8=False)
        boxes = boxes_from_map(ocr.det.run(["out"], feed)[0])
        if not len(boxes):
            raise ValueError("DET FP32 não encontrou linhas em email.jpeg")
        feed = recognition_inputs(ocr, gray, boxes[0], 640)
        lengths, feed["mask"] = recognition_mask(feed.pop("widths"))

    torch.manual_seed(42)
    graph = quantize(model, "W16A16", simulate=True)
    runner = TorchExecutor(graph=graph, device="cpu")
    inputs = {}
    payload = bytearray()
    for name, array in feed.items():
        config = graph.inputs[name].dest_op_configs[0]
        values = encode(torch.from_numpy(array), config, -14)
        payload.extend(values.numpy().astype("<i2", copy=False).tobytes())
        inputs[name] = values.float() * config.scale

    with torch.no_grad():
        output = runner.forward(inputs)[0]
    name, exponent = ("raw", -9) if model == "det" else ("logits", -1)
    expected = encode(output, graph.outputs[name].source_op_config, exponent)
    if model == "det":
        if tuple(expected.shape) != (1, 3, 256, 256):
            raise ValueError(f"Formato DET inesperado: {expected.shape}")
        expected = expected.permute(0, 2, 3, 1)
    else:
        if tuple(expected.shape) != (1, 160, 1698):
            raise ValueError(f"Formato REC inesperado: {expected.shape}")
        logits = expected.numpy().astype(np.float32) * 2**exponent
        text = decode_ctc(ocr.vocab, logits.argmax(axis=-1), lengths, logits)[0]
        print(f"email.jpeg L01 | ESP-PPQ={text!r} | passos válidos={lengths[0]}")
    payload.extend(expected.numpy().astype("<i2", copy=False).tobytes())
    print(f"email.jpeg | {model.upper()} W16A16 | referência {tuple(expected.shape)} | {len(payload)} B")
    return payload, trace_reference(experiment, runner, graph, inputs, model) if trace else b""
