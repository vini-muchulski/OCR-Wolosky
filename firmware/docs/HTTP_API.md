# HTTP API (OCR-Wolosky ESP32-S3)

The firmware serves HTTP on port `80` (`httpd` pinned to Core 0, `recv_wait_timeout = 30 s`, `send_wait_timeout = 30 s`).

| Method and path | Response |
| --- | --- |
| `GET /` | HTML endpoint summary |
| `GET /status` | JSON with model contracts, measured arenas, `dual_core` status and free memory |
| `POST /predict_bin` | JSON with detections (`box`, `score`, `text`), FNV-1a hashes, timings and memory telemetry |

## `GET /status`

```bash
curl -s "http://${ESP32_IP}/status"
```

Key fields:
- `success`, `model_initialized`, `dual_core`
- `input_shape` (`[1, 640, 640, 3]`), `input_dtype` (`"int8"`), `transport_dtype` (`"uint8"`), `input_bytes` (`1228800`), `input_scale` (`1/255`), `input_zero_point` (`-128`), `num_candidates` (`8400`)
- `recognizer_input_shape` (`[1, 48, 1352, 3]`), `recognizer_vocab_size` (`902`)
- `detector_arena_used`, `detector_arena_capacity`, `recognizer_arena_used`, `recognizer_arena_capacity`, `detector_model_bytes`, `recognizer_model_bytes`, `heap_free`, `psram_free`

## `POST /predict_bin`

Send exactly **`1,228,800` bytes** of unsigned RGB (`uint8`) pixels in NHWC row-major order for a `640×640` image with `Content-Type: application/octet-stream`.

```bash
curl -sS \
  -H 'Content-Type: application/octet-stream' \
  --data-binary @image_640x640.rgb \
  "http://${ESP32_IP}/predict_bin"
```

### Response fields

- `success`, `input_width` (`640`), `input_height` (`640`), `num_detections`
- Hashes (hex FNV-1a 32-bit): `input_fnv1a`, `cls_fnv1a`, `bbox_fnv1a`, `obj_fnv1a`
- Timings (microseconds): `receive_us`, `detector_load_us`, `input_copy_us`, `detector_inference_us`, `detector_postprocess_us`, `recognizer_load_us`, `recognizer_inference_us`, `total_processing_us`
- Memory (bytes): `detector_arena_used`, `detector_arena_capacity`, `recognizer_arena_used`, `recognizer_arena_capacity`, `detector_model_bytes`, `recognizer_model_bytes`, `internal_free`, `psram_free`
- `detections`: array of `{ "x1": float, "y1": float, "x2": float, "y2": float, "score": float, "text": string }` (coordinates in `640×640` space; `text` is JSON-escaped UTF-8).

### Errors

Application errors return HTTP `200` with `Content-Type: application/json; charset=utf-8` and `{"success":false,"error_message":"..."}` (e.g., invalid `Content-Length`, receive failure, memory allocation failure, or inference error). Implementation: [main.cpp](../esp32-s3-code/src/main.cpp).
