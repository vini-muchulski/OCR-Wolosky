# OCR-Wolosky Model Card (Full INT8)

Two-stage OCR pipeline deployed in [firmware/esp32-s3-code/data/](../esp32-s3-code/data/) as Full INT8 TFLite FlatBuffers (zero float tensors, zero offset-based buffers).

## 1. Detector — `yunet_n_detector_int8.tflite`

| Property | Value |
| --- | --- |
| Size | `169,896` bytes (`165.9 KiB`) |
| Input | `[1, 640, 640, 3]` `INT8` (`1,228,800` bytes), `scale = 1/255`, `zero_point = -128` |
| Quantization | `q = int8(pixel_u8 - 128)` |
| Outputs | 9 `INT8` tensors (`cls`, `bbox`, `obj` at strides `8`, `16`, `32` → `80×80`, `40×40`, `20×20`; `8,400` candidates) |
| Output index map | `cls`: `{2, 1, 5}` · `bbox`: `{8, 0, 7}` · `obj`: `{3, 6, 4}` (strides `8, 16, 32`) |
| Operators (6) | `PAD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `MAX_POOL_2D`, `RESIZE_NEAREST_NEIGHBOR`, `ADD` |
| Peak single-op activation | `3.12 MiB` |
| Host INT8 metrics | `mAP@50 = 0.4395`, `mAP@50-95 = 0.1723` |

Box decoding (`exp` clamped to `[-20, 20]`, `sigmoid` clamped to `[-60, 60]`) and NMS (`score_threshold = 0.25`, `nms_iou = 0.45`) run outside the TFLite graph.

## 2. Recognizer — `ocr_recognizer_int8.tflite`

| Property | Value |
| --- | --- |
| Size | `3,065,536` bytes (`2.92 MiB`) |
| Input | `[1, 48, 1352, 3]` `INT8` (`194,688` bytes), `scale = 2/255` (`0.0078431377`), `zero_point = -1` |
| Preprocessing | Aspect-preserving bilinear resize into `48×1352` white (`255`) canvas, vertically centered and left-aligned; normalize `(x/255 - 0.5) / 0.5` then quantize |
| Output | `[1, 43, 902]` `INT8` (`38,786` bytes), `scale = 1.4970224`, `zero_point = 122` |
| Vocabulary | [ocr_config.json](../esp32-s3-code/data/ocr_config.json) (`902` classes, `blank_index = 0`) |
| Operators (5) | `CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `MEAN`, `RESHAPE` |
| Peak single-op activation | `1.86 MiB` |

Greedy CTC decoding runs directly on raw `INT8` logits (`argmax` over the 902 classes per step, collapse consecutive duplicates, drop `blank_index = 0`).

## Host Reference

End-to-end NumPy reference pipeline: [teste_inferencia_tflite.py](../../teste_inferencia_tflite/teste_inferencia_tflite.py).
