# Quickstart

## Requirements

- ESP32-S3 DevKitC-1 N16R8 (16 MB flash QIO, 8 MB PSRAM OPI) and a USB data cable.
- Git, PlatformIO Core, Python 3, and a Wi-Fi network shared by the host and board.

## Prepare the checkout

From the repository root, initialize the submodules and apply the local TFLite Micro patches:

```bash
git submodule update --init --recursive
./firmware/components/apply_patches.sh
```

Configure the Wi-Fi SSID and password in [main.cpp](../esp32-s3-code/src/main.cpp).

## Flash the firmware and models

```bash
cd firmware/esp32-s3-code
pio run -e esp32s3
pio run -e esp32s3 -t upload
pio run -e esp32s3 -t uploadfs
pio device monitor -e esp32s3
```

`uploadfs` writes the artifacts from [data/](../esp32-s3-code/data/) (`yunet_n_detector_int8.tflite`, `ocr_recognizer_int8.tflite`, `ocr_config.json`) to the `littlefs` partition (`0x9E0000`).

## Run the host client

From `firmware/esp32-s3-code/`, replace `ESP32_IP` with the address printed in the serial monitor:

```bash
export ESP32_IP=192.168.10.7
curl "http://${ESP32_IP}/status"
uv run --with numpy --with requests --with opencv-python --with matplotlib python/teste_inferencia.py
```

If LittleFS fails to mount or a model cannot be opened, repeat `pio run -e esp32s3 -t uploadfs`. For output mismatches against the host reference ([teste_inferencia_tflite.py](../../teste_inferencia_tflite/teste_inferencia_tflite.py)), compare `input_fnv1a` first. [Debugging playbook](TFLM_DEBUG_PLAYBOOK.md)
