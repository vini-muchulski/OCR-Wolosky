import argparse
import csv

import cv2
import numpy as np
import onnxruntime as ort
from indra_ocr import OrtOCR
from indra_ocr.det_post import decode, page_to_input
from PIL import Image
from rapidfuzz.distance import Levenshtein

from evaluate_detection import IMAGES, REFERENCES, ROOT, decode_ctc, letterbox, normalize, reading_order, recognition_inputs

ATOL = 1e-4
RTOL = 1e-4


def compare(original, prepared, label):
    if original.shape != prepared.shape:
        raise ValueError(f"{label}: formatos diferentes {original.shape} e {prepared.shape}")
    np.testing.assert_allclose(prepared, original, atol=ATOL, rtol=RTOL, equal_nan=False, err_msg=label)
    return float(np.max(np.abs(original - prepared), initial=0))


def boxes_from_map(output):
    boxes = decode(output[0])
    if len(boxes):
        boxes[:, :4] = boxes[:, :4].clip(0, 512)
        boxes = reading_order(boxes)
    return boxes


def restore_detector_map(raw):
    output = raw.copy()
    output[:, 1:] = 8.0 * np.logaddexp(0.0, raw[:, 1:])
    return output


def recognition_mask(widths):
    lengths = np.minimum((widths + 3) // 4, 160)
    mask = np.arange(160) < lengths[:, None, None]
    return lengths, mask.astype(np.float32)


def prepared_reading(ocr, session, feed):
    if any(v.name == "mask" for v in session.get_inputs()):
        lengths, mask = recognition_mask(feed["widths"])
        logits = session.run(["logits"], {"x": feed["x"], "mask": mask})[0]
    else:
        lengths, logits = session.run(["lengths", "logits"], feed)
    ids = logits.argmax(axis=-1)
    text, _, _ = decode_ctc(ocr.vocab, ids, lengths, logits)
    return text, ids, lengths, logits


def validate(det_path, rec_path):
    cv2.setNumThreads(1)
    ocr = OrtOCR(ROOT / "hf_data", threads=1, adaptive=False, rec_int8=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    det, rec = [ort.InferenceSession(str(p), options, providers=["CPUExecutionProvider"])
                for p in (det_path, rec_path)]
    with REFERENCES.open(encoding="utf-8") as file:
        references = list(csv.reader(file, delimiter="\t"))

    count = edits = chars = word_edits = words = 0
    print(f"\nParidade ONNX | atol={ATOL} | rtol={RTOL}")
    for filename, reference in references:
        with Image.open(IMAGES / filename) as image:
            gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        gray = letterbox(gray, 512)
        ink, _ = page_to_input(gray, 512)
        feed = {"x": ink[None, None]}
        original_map = ocr.det.run(["out"], feed)[0]
        if det.get_outputs()[0].name == "raw":
            prepared_map = restore_detector_map(det.run(["raw"], feed)[0])
        else:
            prepared_map = det.run(["out"], feed)[0]
        det_error = compare(original_map, prepared_map, f"{filename} DET")
        original_boxes = boxes_from_map(original_map)
        prepared_boxes = boxes_from_map(prepared_map)
        compare(original_boxes, prepared_boxes, f"{filename} caixas")

        texts = []
        rec_error = 0.0
        for i, (box, new_box) in enumerate(zip(original_boxes, prepared_boxes), 1):
            label = f"{filename} L{i:02}"
            inputs = recognition_inputs(ocr, gray, box, 640)
            ids, lengths, logits = ocr.rec.run(["ids", "lengths", "logits"], inputs)
            expected = decode_ctc(ocr.vocab, ids, lengths, logits)[0]
            text, new_ids, new_lengths, new_logits = prepared_reading(ocr, rec, inputs)
            rec_error = max(rec_error, compare(logits, new_logits, label))
            np.testing.assert_array_equal(lengths, new_lengths, err_msg=label)
            n = int(lengths[0])
            np.testing.assert_array_equal(ids[0, :n], new_ids[0, :n], err_msg=label)
            if text != expected:
                raise ValueError(f"{label} REC: {expected!r} != {text!r}")
            if not np.array_equal(box[:4], new_box[:4]):
                new_inputs = recognition_inputs(ocr, gray, new_box, 640)
                text = prepared_reading(ocr, rec, new_inputs)[0]
                if text != expected:
                    raise ValueError(f"{label} DET + REC: {expected!r} != {text!r}")
            texts.append(text)

        prediction = normalize(" ".join(texts))
        reference = normalize(reference)
        edits += Levenshtein.distance(reference, prediction)
        chars += len(reference)
        word_edits += Levenshtein.distance(reference.split(), prediction.split())
        words += len(reference.split())
        count += len(texts)
        print(f"{filename:<24} {len(texts):2} regiões | erro máx. DET={det_error:.3e} REC={rec_error:.3e}")
    if not count:
        raise ValueError("Nenhuma região para validar o REC")
    print(f"Paridade OK | {count} regiões | CER {edits / chars:.2%} | WER {word_edits / words:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--espdl-ready", action="store_true", help="Validar os grafos com máscara e Softplus externos")
    suffix = "_espdl_ready" if parser.parse_args().espdl_ready else ""
    validate(ROOT / f"build/detector_512{suffix}.onnx", ROOT / f"build/recognizer_640{suffix}.onnx")
