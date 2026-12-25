# Porting the Shared ESP32-S3 Components

This repository shares `esp-tflite-micro` (`v1.4.4`), `esp-nn` (`v1.6.0-3-g8ffbc88`), and `esp_littlefs` (`v1.23.4`) under `firmware/components/`. [Versions and local patches](PROVENANCE.md)

## 1. Add the Components to an ESP-IDF / PlatformIO Project

Point `EXTRA_COMPONENT_DIRS` to `firmware/components` before including `project.cmake` in `firmware/esp32-s3-code/CMakeLists.txt`:

```cmake
list(APPEND EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../components")
```

Declare `esp_littlefs` and `tflite-lib` in `firmware/esp32-s3-code/src/CMakeLists.txt` (`REQUIRES`), and remove `src/idf_component.yml` / `dependencies.lock` so the ESP-IDF Component Manager does not pull duplicate components.

On a fresh clone, apply the versioned `v1.4.4` patches from the repository root:

```bash
./firmware/components/apply_patches.sh
```

## 2. Application Checklist for TFLM `v1.4.4` (OCR-Wolosky)

1. **Headers (`v1.4.3+` API):** include `tensorflow/lite/micro/schema/schema_generated.h`; do not include the removed `tflite_bridge/micro_error_reporter.h`. Do not patch `micro_graph.cc` in CMake (replaced by `micro_interpreter_graph.cc`).
2. **Op registration (`MicroMutableOpResolver<8>` for both models):**
   - Detector (`yunet_n_detector_int8.tflite`): `PAD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `MAX_POOL_2D`, `RESIZE_NEAREST_NEIGHBOR`, `ADD`.
   - Recognizer (`ocr_recognizer_int8.tflite`): `CONV_2D`, `DEPTHWISE_CONV_2D`, `ADD`, `MEAN`, `RESHAPE`.
3. **Tensor layout:** both TF/Keras exports are `NHWC` and use inline FlatBuffer buffers (`offset_buffers = 0`).
4. **PSRAM budget (8 MiB):** do not keep both interpreters and arenas allocated simultaneously; reuse a single shared tensor arena sequentially across detection and recognition.
5. **LittleFS filename limit:** keep filenames in `data/` ≤ 31 characters (`mklittlefs` uses `LFS_NAME_MAX = 32`).

## 3. Verify the Optimized Build

Toggle ESP-NN kernels via Kconfig in `sdkconfig.defaults` (delete `sdkconfig.esp32s3` and rebuild cleanly after changing `sdkconfig.defaults`):

```ini
CONFIG_ESP_TFLITE_MICRO_USE_ESP_NN=y
```

To verify linked ESP32-S3 SIMD symbols against `.pio/build/esp32s3/`:

```bash
"$NM" firmware.elf | rg ' T esp_nn.*_esp32s3'
"$NM" -A libtflite-lib.a | rg ' U esp_nn'
```

[Debugging playbook](TFLM_DEBUG_PLAYBOOK.md) · [Model card](MODEL_CARD.md)
