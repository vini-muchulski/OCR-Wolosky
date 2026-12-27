---
license: apache-2.0
library_name: onnxruntime
pipeline_tag: image-to-text
tags:
  - ocr
  - onnx
  - cpu
  - layout
  - tables
  - document-parsing
---

<p align="center">
  <img src="https://huggingface.co/datalab-to/indra-ocr/resolve/main/assets/datalab-logo.png" alt="Datalab Logo" width="150"/>
</p>
<h1 align="center">Indra Tiny</h1>
<p align="center">
  <a href="https://github.com/datalab-to/indra"><img src="https://img.shields.io/badge/GitHub-indra-black?logo=github" alt="GitHub"></a>
  <a href="https://pypi.org/project/indra-ocr/"><img src="https://img.shields.io/pypi/v/indra-ocr" alt="PyPI"></a>
  <a href="https://opensource.org/licenses/Apache-2.0"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License: Apache 2.0"></a>
  <a href="https://www.datalab.to/community?utm_source=hf-indra-tiny&utm_medium=model-card"><img src="https://img.shields.io/badge/Slack-Join%20the%20community-4A154B?logo=slack&logoColor=white" alt="Slack"></a>
</p>

Indra Tiny is the smallest model set of [Indra OCR](https://huggingface.co/datalab-to/indra-ocr): 6 ONNX
models with 975 KB of weights between them. It finds and reads text lines, fixes page rotation and skew,
labels 10 kinds of layout block, puts the blocks in reading order, and rebuilds tables as HTML with
`rowspan` and `colspan`. It runs on a CPU with ONNX Runtime and no PyTorch or GPU, and it's small enough
to run in a web page: [try it in your browser](https://www.datalab.to/indra-tiny?utm_source=hf-indra-tiny&utm_medium=model-card#demo).

## Intended use

- **For:** printed Latin-script documents (English, and the other languages written in the Latin
  alphabet): scans, photos of pages and PDFs, where size matters: in a web page, on an edge device,
  or as a fast first pass in a CPU pipeline.
- **Not for:** handwriting, math, non-Latin scripts, badly degraded scans, or deeply nested tables
  without borders. Digital PDF text layers still work in any script. For those, use the default
  [Indra OCR](https://huggingface.co/datalab-to/indra-ocr) models (about 114 MB) or the hosted
  [Datalab API](https://www.datalab.to/?utm_source=hf-indra-tiny&utm_medium=model-card).

## Quickstart

The models run inside the [`indra-ocr`](https://github.com/datalab-to/indra) package, which downloads
them on the first run.

```shell
pip install -U indra-ocr
indra-ocr page.png --variant tiny
```

```python
import indra_ocr

conv = indra_ocr.load(variant="tiny")
```

## Files

| File | What it does |
|---|---|
| `det.onnx` | Finds text lines |
| `rec.onnx` | Reads each line (Latin characters) |
| `orient.onnx` | Detects page rotation |
| `order.onnx` | Labels layout blocks and puts them in reading order |
| `tsr_split.onnx`, `tsr_rel.onnx` | Find table rows, columns and spanning cells |
| `meta.json`, `table_verify.json` | Vocabulary, labels and settings the package reads |

## Tested versions

| | Tested |
|---|---|
| Python | 3.10 to 3.13 |
| Platforms | Linux (x86_64, aarch64), macOS (Apple silicon) |
| ONNX Runtime | 1.19 or later: `orient`, `tsr_split` and `tsr_rel` store INT4 weights. The package checks the version and says so if it's older. |

## Benchmarks

OmniParseBench (omni-parse-bench 1.0.0rc1, 2,937 pages, none used in training, math off), on a CPU:

| Engine | Model size | English score (0 to 100) |
|---|---:|---:|
| **Indra Tiny** | **0.98 MB** | **66.22** |
| PP-OCRv6 small | 31.2 MB | 20.45 |
| Tesseract (English) | 4.1 MB | 13.41 |

Tesseract and PP-OCR output text lines only, so they score 0 on tables and get no credit for layout. On
text alone (0 to 1), Indra Tiny scores 0.398 and PP-OCRv6 small 0.352. How the models fit under 1 MB, and
an explorer of the recognizer's last layer, are in the
[blog post](https://www.datalab.to/blog/indra-tiny-launch?utm_source=hf-indra-tiny&utm_medium=model-card).

## License

The model weights and the `indra-ocr` code are both under the Apache 2.0 license ([LICENSE](LICENSE)).
The default Indra OCR models in [`datalab-to/indra-ocr`](https://huggingface.co/datalab-to/indra-ocr)
have their own license.

## Community

Join the [Datalab Slack community](https://www.datalab.to/community?utm_source=hf-indra-tiny&utm_medium=model-card)
for questions and release news. Changes to the Datalab platform are in the
[changelog](https://docs.datalab.to/platform/changelog). Report bugs in
[GitHub issues](https://github.com/datalab-to/indra/issues).
