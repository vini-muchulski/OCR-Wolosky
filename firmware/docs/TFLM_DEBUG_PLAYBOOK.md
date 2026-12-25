# TFLite Micro Debugging Playbook

## 1. Host vs. Device Bisection Protocol

1. **Fix the reference:** run the exact deployed `.tflite` artifact from `data/` on both PC LiteRT (`OpResolverType.BUILTIN_REF`) and ESP32-S3, using identical RGB bytes, normalization, quantization, and tensor layout (`NCHW` vs. `NHWC`).
2. **Verify input parity first:** compare `X-Input-FNV1A` against the host-quantized input tensor. Stop and fix preprocessing or layout (`NCHW` vs. `NHWC`) before inspecting any operators.
3. **Compare raw logits:** request raw INT8 logits (`X-Return-Logits: 1`). Never rely on post-processed masks alone; check exact-match ratio, `max_abs_diff`, `mean_abs_diff`, and `X-Logits-FNV1A`.
4. **A/B test ESP-NN vs. TFLM reference:** set `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=n` in `sdkconfig.defaults`, delete `sdkconfig.esp32s3`, run a clean build, and re-test.
   - If the error disappears with `USE_ESP_NN=n`: the bug is in an `esp-nn` kernel wrapper; bisect with `ESP_NN_BISECT_REF` in `tflite-lib/CMakeLists.txt`.
   - If the error persists with the exact same logits hash: `esp-nn` is ruled out; the bug is in TFLM reference kernels, tensor allocation, or FlatBuffer loading.
5. **Trace every operator (`OPTRACE`):** instrument `MicroInterpreterGraph::InvokeSubgraph()` immediately after `registration->invoke()` (before the arena is overwritten) to log `(op, name, tensor, bytes, hash, min, max, sum)` per output tensor, and diff against LiteRT (`experimental_preserve_all_tensors=True`).

### Commands (`plant_seg_fast_scnn_v2_192px`)

```bash
# 1. Host reference (saves python/results_pc/<stem>_logits_pc.npy)
uv run --with ai-edge-litert --with numpy --with pillow --with matplotlib \
  python/inferencia_pc.py 25

# 2. Device inference (automatically compares logits against PC reference)
ESP32_IP=<DEVICE_IP> uv run --with numpy --with pillow --with requests --with matplotlib \
  python/teste_inferencia.py 25

# 3. Serial OPTRACE capture (Terminal 1, while running step 2 in Terminal 2)
script -q -f -c "pio device monitor" python/results/optrace_esp32.log

# 4. Operator-by-operator diff (PC vs. ESP32)
uv run --with ai-edge-litert --with numpy --with pillow \
  python/trace_operadores_pc.py python/results/optrace_esp32.log 25
```

Disable `-DENABLE_OPTRACE` in `firmware/components/tflite-lib/CMakeLists.txt` before measuring final inference latency.

---

## 2. Common Failure Modes When Porting New Models to ESP32-S3 TFLM

Use this checklist whenever reusing `firmware/components/` in another project:

### A. Offset-Based FlatBuffer Weights (`Buffer.offset` / `Buffer.size` with `Buffer.data = nullptr`)
- **When it happens:** Models exported by `ai_edge_quantizer` (`result.export_model`) or modern LiteRT pipelines store constant weight/bias buffers ≥ 1 KB appended to the end of the `.tflite` file via `Buffer.offset` + `Buffer.size`, leaving `Buffer.data = nullptr`.
- **Signature symptoms:**
  - `X-Input-FNV1A` matches PC bit-for-bit.
  - `esp-nn` ON and `esp-nn` OFF return the **exact same corrupted logits hash**.
  - `OPTRACE` matches PC on early layers with small weights (< 1 KB, stored inline in `Buffer.data`) and diverges suddenly on the first layer with a weight tensor ≥ 1 KB (e.g., `op=5 CONV_2D`, `T66` = `1,536 B` in `fast_scnn_192_int8.tflite`).
  - Downstream `CONV_2D` layers saturate to `-128` or `+127`, masks collapse to edge/grid artifacts (`FG-IoU` `0.5791` → `0.0231`), and `X-Arena-Used` is abnormally inflated (all offset-based weight tensors are allocated as uninitialized `kTfLiteArenaRw` buffers inside the tensor arena).
- **Root cause:** Stock TFLite Micro `v1.4.4` `GetFlatbufferTensorBuffer()` (`micro_allocator.cc`) only checks `buffer->data()` and ignores `buffer->offset()`/`buffer->size()`.
- **Fix (applied in `firmware/components/tflite-lib`):**
  1. `GetFlatbufferTensorBuffer()` resolves `model_base + buffer->offset()` with bounds check (`offset <= model_bytes && size <= model_bytes - offset`) when `buffer->data() == nullptr`.
  2. Application code **must call** `interpreter->SetModelBuffer(model_buffer, model_bytes)` **before** `AllocateTensors()`.
- **Verified result (`plant_seg_fast_scnn_v2_192px`, `TEST_ID=25`):**
  - `74/74` operators bit-exact vs. LiteRT (`max_abs_diff = 0`, `mean_abs_diff = 0.000000`, `X-Logits-FNV1A = 9c6ecb4c`, `FG-IoU = 0.5791`).
  - `X-Arena-Used` dropped from `1,922,400 B` to **`709,552 B` (`692.9 KiB`, −63.1%)**.

### B. Unsupported Operators or Tensor Ranks from PyTorch / `litert_torch`
- **When it happens:** `AdaptiveAvgPool2d` with non-divisible input dimensions (e.g., `320 / 32 = 10` feeding `PSPModule` stages `(1, 2, 3, 6)` in `Fast-SCNN 320×320`).
- **Signature symptoms:** `AllocateTensors()` fails with missing op (`BuiltinOperator_SELECT`, opcode 64 — TFLM `v1.4.4` only registers `SELECT_V2`, opcode 123) or `Prepare()` fails in `broadcast_to.cc` (`BroadcastTo only supports 1-5D tensor`, `kMaxDims = 5`).
- **Fix:** Choose an input resolution divisible by the pooling stages (e.g., `192 × 192` → `192 / 32 = 6`) or replace non-divisible adaptive pooling prior to export.

### C. Tensor Layout (`NCHW` vs. `NHWC`) and Post-Processing Mismatch
- **When it happens:** `litert_torch` exports models with `NCHW` I/O (`[1, 3, H, W]` → `[1, C, H, W]`), whereas Keras/TF exports use `NHWC` (`[1, H, W, 3]`).
- **Signature symptoms:** `InitializeInterpreter` shape mismatch, or `X-Input-FNV1A` mismatch if interleaved RGB bytes are quantized linearly instead of planar `dst[c * H * W + p]`. For binary 1-channel logit outputs, threshold with `q >= output_zero_point` (`logit >= 0.0` ⇔ `sigmoid >= 0.5`), not `argmax`.

### D. LittleFS Filename Length Limit (`LFS_NAME_MAX = 32`)
- **When it happens:** PlatformIO's prebuilt `mklittlefs` enforces `LFS_NAME_MAX = 32` (max 31 chars excluding null terminator).
- **Signature symptoms:** `pio run -t uploadfs` fails or `fopen("/littlefs/...")` returns `NULL`.
- **Fix:** Keep filenames inside `data/` ≤ 31 characters (e.g., `fast_scnn_192_int8.tflite`).

### E. Build / Submodule Conflicts (`v1.4.4`)
- **Missing `esp_nn.h` or duplicate component errors:** Ensure `tflite-lib/CMakeLists.txt` declares `set(priv_req esp-nn)`, `tflite-lib/idf_component.yml` and application `src/idf_component.yml` are removed when using local submodules (`esp-nn`, `esp_littlefs`), and `EXTRA_COMPONENT_DIRS` resolves to `firmware/components`.
- **Removed headers in TFLM `v1.4.3+`:** Use `tensorflow/lite/micro/schema/schema_generated.h`; do not include `tflite_bridge/micro_error_reporter.h`.
- **Stale `sdkconfig.esp32s3`:** Changing `sdkconfig.defaults` (e.g., `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN`) has no effect until `sdkconfig.esp32s3` is deleted or cleaned.

### F. Missed `esp-nn` Fast-Path on Pointwise `1×1` Convs with Redundant `dilation > 1`
- **When it happens:** Encoders patched for dilated output stride (e.g., `segmentation_models_pytorch` `make_dilated(output_stride=16)` on MobileNetV2 inside DeepLabV3+) set `dilation = (2, 2)` on all `nn.Conv2d` layers of the final stage, including pointwise `1×1` convolutions where dilation is mathematically a no-op.
- **Signature symptoms:** `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y` is enabled and outputs are exact, yet inference is `10×–20×` slower than expected from GFLOPs (e.g., `111.76 s` instead of `~7–12 s` on `DeepLabV3+ MobileNetV2 192×192`, where 9 pointwise `1×1` layers with `dilation=(2, 2)` account for `~235M MACs` / `28.2%` of the network).
- **Root cause:** Stock `esp-tflite-micro v1.4.4` `kernels/esp_nn/conv.cc` (`EvalQuantizedPerChannel()`) checks only `dilation_width_factor == 1 && dilation_height_factor == 1`, falling back to scalar `reference_integer_ops::ConvPerChannel` (~`80×` slower) even when `filter_width == 1 && filter_height == 1` (`Prepare()` already allocates `esp-nn` scratch unconditionally).
- **Fix (applied in `firmware/components/tflite-lib`, versioned as `conv-1x1-dilation-fastpath.patch`):** Treat `(filter_height == 1 && filter_width == 1)` as undilated in `EvalQuantizedPerChannel()` of `kernels/esp_nn/conv.cc` (bit-identical output, no `.tflite` re-export needed, zero arena increase).

### G. Historical Regressions (Older TFLM / `onnx2tf` Exports)
- **Static tensor shapes:** LiteRT dynamically resizes misdeclared batch dims (e.g., `SPACE_TO_BATCH_ND → DEPTHWISE_CONV_2D → BATCH_TO_SPACE_ND`); TFLM requires exact static shapes in the FlatBuffer.
- **Uninitialized `SPACE_TO_BATCH_ND` INT8 padding:** Filled padding with `0xAA` (`-86`) in TFLM `v1.3.8`; fixed upstream in `esp-tflite-micro` `v1.4.3+`.
- **`CONCATENATION` input limit:** Stock TFLM caps `kMaxInputNum = 10` (`concatenation.cc`); patch only if a model concatenates > 10 tensors.
