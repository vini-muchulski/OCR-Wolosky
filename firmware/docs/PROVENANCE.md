# Component Provenance — `firmware/components/`

This directory holds all shared ESP32-S3 firmware dependencies as **upstream Git submodules** plus minimal patches stored in the main repository under `firmware/components/patches/`. No upstream third-party trees are vendored into the main Git history.

| Component | Upstream | Version / Tag | Commit |
| --- | --- | --- | --- |
| `tflite-lib` | `https://github.com/espressif/esp-tflite-micro.git` | `v1.4.4` | `131773e` |
| `esp-nn` | `https://github.com/espressif/esp-nn.git` | `v1.6.0-3-g8ffbc88` | `8ffbc88` |
| `esp_littlefs` | `https://github.com/joltwallet/esp_littlefs.git` | `v1.23.4` | `999328e` (recursive `littlefs` `v2.11.3` / `6cb4e86`) |

---

## 1. `tflite-lib/` — TensorFlow Lite Micro (Submodule)

- **Upstream:** `https://github.com/espressif/esp-tflite-micro` (`v1.4.4`)
- **API differences vs. `v1.3.8`:**
  - `schema_generated.h` moved to `tensorflow/lite/micro/schema/schema_generated.h`.
  - `tflite_bridge/micro_error_reporter.h` was removed.
  - `CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN` (Kconfig, default `y`) toggles `-DESP_NN` cleanly without editing CMake flags.
  - `SPACE_TO_BATCH_ND` INT8 padding fix is already upstream (`v1.4.3+`).

### Versioned Patches (`firmware/components/patches/tflite-lib/`)

Generated directly against tag `v1.4.4` (`131773e`):

| Patch | Files Modified | Purpose |
| --- | --- | --- |
| `cmake-esp-nn-requirement.patch` | `CMakeLists.txt` | Sets `set(priv_req esp-nn)` to link against the local `firmware/components/esp-nn` submodule |
| `disable-component-manager.patch` | `idf_component.yml` (deleted) | Prevents the ESP-IDF Component Manager from downloading a duplicate `espressif/esp-nn` into `managed_components/` |
| `buffer-offset-support.patch` | `micro_allocator.h`, `micro_allocator.cc`, `micro_interpreter.h` | Adds `SetModelBuffer(model_buffer, model_bytes)` and bounds-checked `Buffer.offset()`/`Buffer.size()` resolution in `GetFlatbufferTensorBuffer()` for `.tflite` files exported by `ai_edge_quantizer` |
| `conv-1x1-dilation-fastpath.patch` | `kernels/esp_nn/conv.cc` | Treats pointwise `1×1` `CONV_2D` kernels as undilated in `EvalQuantizedPerChannel()` so layers emitted with redundant `dilation > 1` (e.g., `segmentation_models_pytorch` `output_stride=16`) stay on the SIMD `esp-nn` fast-path (`Prepare()` already allocates scratch unconditionally) |

*(Temporary `-DENABLE_OPTRACE` instrumentation was removed after verifying 74/74 operator parity.)*

---

## 2. `esp-nn/` — SIMD Kernels (Submodule)

- **Upstream:** `https://github.com/espressif/esp-nn` (`v1.6.0-3-g8ffbc88`)
- Provides ESP32-S3 assembly/SIMD kernels for `CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `MUL`, `AVERAGE_POOL_2D`, `QUANTIZE`, `PAD`, `REDUCE` (`SUM`), and `TRANSPOSE`.
- Default Kconfig preserves bit-exact requantization (`CONFIG_NN_SKIP_NUDGE=n`).

---

## 3. `esp_littlefs/` — LittleFS Component (Submodule)

- **Upstream:** `https://github.com/joltwallet/esp_littlefs` (`v1.23.4`, initialized with `--recursive` for its nested `littlefs` `v2.11.3` submodule).
- Declared directly via `REQUIRES ... esp_littlefs` in application `src/CMakeLists.txt` (no `idf_component.yml` or `managed_components/` required).
- PlatformIO's prebuilt `mklittlefs` enforces `LFS_NAME_MAX = 32` (filenames inside `data/` must be ≤ 31 characters).

---

## 4. Restoring Build State After a Fresh Clone

Git submodules do not track local working-tree patches; apply the versioned `v1.4.4` patches from the repository root right after cloning:

```bash
git clone --recurse-submodules <REPO_URL>
cd <REPO_DIR>
./firmware/components/apply_patches.sh
```

`apply_patches.sh` is idempotent and skips patches already applied (`git apply --reverse --check`).

> Applying the patches leaves `firmware/components/tflite-lib` dirty by design. Before running `git submodule update` or changing the `tflite-lib` tag, revert the working tree (`git -C firmware/components/tflite-lib checkout -- .`), update, and re-apply/regenerate the patches.

---

## 5. Validation Status (`plant_seg_fast_scnn_v2_192px`, `TEST_ID=25`)

| Build | Latency | Arena Used | Parity vs. PC LiteRT |
| --- | ---: | ---: | --- |
| Pre-fix, `esp-nn` ON (no `OPTRACE`) | `0.567 s` | `1,922,400 B` | Diverged from `op=5` (`X-Logits-FNV1A = f46b5ef7`, `FG-IoU = 0.0231`) |
| Pre-fix, `esp-nn` OFF (no `OPTRACE`) | `45.008 s` | `1,920,864 B` | Bit-identical to `esp-nn` ON (`f46b5ef7`, ~79.4× speedup confirmed) |
| **Post-fix (`Buffer.offset`), `esp-nn` ON + `OPTRACE`** | `1.122 s` *(with serial trace)* | **`709,552 B`** *(−63.1%)* | **74/74 ops bit-exact** (`X-Logits-FNV1A = 9c6ecb4c`, `max_abs_diff = 0`, `FG-IoU = 0.5791`) |
| Clean production build (`-DENABLE_OPTRACE` removed) | `0.519 s` (`1.93 FPS`, `2,295` imgs) | `709,552 B` | Full PlantSeg v2 test set: `FG-IoU = 0.4922`, `PR-AUC = 0.7348` |

See [TFLite Micro Debugging Playbook](TFLM_DEBUG_PLAYBOOK.md) for the full diagnostic procedure and failure-mode checklist.
