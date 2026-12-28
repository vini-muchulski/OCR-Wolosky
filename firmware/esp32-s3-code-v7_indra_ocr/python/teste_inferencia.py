import argparse
import csv
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import cv2
import numpy as np
from PIL import Image
from rapidfuzz.distance import Levenshtein

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parents[1] / "experimentos_esp_dl" / "indra_tiny"))
from evaluate_detection import IMAGES, REFERENCES, letterbox, normalize, plot


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ip")
    args = parser.parse_args()
    url = f"http://{args.ip}"
    with urlopen(f"{url}/status", timeout=10) as response:
        if json.load(response) != {"model": "indra-w16a16", "format": "gray8", "size": 512}:
            raise ValueError("Servidor incompatível com Indra W16A16")
    folder = ROOT / "python" / "results_http"
    folder.mkdir(exist_ok=True)
    with REFERENCES.open(encoding="utf-8") as file:
        references = list(csv.reader(file, delimiter="\t"))
    chars = edits = words = word_edits = 0
    with (folder / "results.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "lines", "det_us", "rec_us", "total_us", "cer", "wer", "reference", "prediction"])
        for name, target in references:
            with Image.open(IMAGES / name) as image:
                gray = cv2.cvtColor(np.asarray(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
            canvas = letterbox(gray, 512)
            request = Request(f"{url}/predict_bin", data=canvas.tobytes(),
                              headers={"Content-Type": "application/octet-stream"})
            with urlopen(request, timeout=180) as response:
                result = json.load(response)
            lines = result["detections"]
            boxes = [(*line["box"], line["confidence"]) for line in lines]
            readings = [(line["text"], line["confidence"], []) for line in lines]
            target = normalize(target)
            text = normalize(" ".join(line["text"] for line in lines))
            ce = Levenshtein.distance(target, text)
            we = Levenshtein.distance(target.split(), text.split())
            chars += len(target)
            words += len(target.split())
            edits += ce
            word_edits += we
            cer, wer = ce / len(target), we / len(target.split())
            total = result["total_processing_us"]
            print(f"{name} | {len(lines)} linhas | OCR {total / 1e6:.3f} s | "
                  f"CER {cer:.2%} | WER {wer:.2%} | PSRAM {result['psram_free']} B")
            for i, line in enumerate(lines, 1):
                print(f"L{i:02}: {line['text']}")
            writer.writerow([name, len(lines), result["detector_inference_us"], result["recognizer_inference_us"],
                             total, cer, wer, target, text])
            file.flush()
            plot(folder / f"{Path(name).stem}.png", Image.fromarray(canvas).convert("RGB"), boxes, readings, cer, wer)
    print(f"CER {edits / chars:.2%} | WER {word_edits / words:.2%} | {folder}")


if __name__ == "__main__":
    main()
