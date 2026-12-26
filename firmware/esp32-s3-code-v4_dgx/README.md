# Aplicação ESP-IDF para OCR Full INT8 (`v4_dgx`) no ESP32-S3

Firmware ESP32-S3 (ESP-IDF via PlatformIO) que executa o pipeline **OCR-Wolosky** completo em **TensorFlow Lite Micro (`v1.4.4`) + ESP-NN (`v1.6.0-3-g8ffbc88`, dual-core)** com o reconhecedor compacto **`v4_dgx`**:

1. **Detecção:** `yunet_n_detector_int8.tflite` (`640×640`, 9 saídas, decode + NMS).
2. **Reconhecimento:** `ocr_recognizer_int8.tflite` (`48×384`, MobileNetV2 truncada em `block_12_add`, `output_stride = 16`, `24` steps CTC, `122` classes ASCII + PT-BR), com dimensões, stride, normalização e vocabulário carregados em runtime de `/littlefs/ocr_config.json`.

## Estrutura

- `src/main.cpp`: LittleFS, Wi-Fi, parser `cJSON` de `ocr_config.json`, carregamento residente dos dois modelos em PSRAM, execução sequencial na `shared_arena`, pré/pós-processamento e API HTTP.
- `data/`: artefatos gravados na partição `littlefs` (`yunet_n_detector_int8.tflite`, `ocr_recognizer_int8.tflite`, `ocr_config.json`).
- `python/teste_inferencia.py`: cliente HTTP que envia imagens `640×640`, valida `input_fnv1a`, ordena palavras por linhas e salva visualizações anotadas.
- `CMakeLists.txt`: registra `../components` (`tflite-lib`, `esp-nn`, `esp_littlefs`).
- `platformio.ini`, `sdkconfig.defaults`, `partitions.csv`: ESP32-S3 N16R8 (Flash 16 MB QIO, PSRAM 8 MB OPI, CPU 240 MHz, ESP-NN, partição `littlefs` de `0x9E0000`).

## Contrato dos modelos

| Estágio | Arquivo em `/littlefs/` | Entrada (`INT8`) | Saída (`INT8`) | Arena medida / limite |
| --- | --- | --- | --- | --- |
| Detector | `yunet_n_detector_int8.tflite` (`169.896 B`) | `[1, 640, 640, 3]` (`1.228.800 B`, `scale=1/255`, `zp=-128`) | 9 tensores (`80×80`, `40×40`, `20×20`; `8.400` candidatos) | `3.339.612` / `3.506.176 B` |
| Reconhecedor (`v4_dgx`) | `ocr_recognizer_int8.tflite` (`867.432 B`) | `[1, 48, 384, 3]` (`55.296 B`, `scale=2/255`, `zp=-1`) | `[1, 24, 122]` (`2.928 B`, `scale=0,3074`, `zp=12`) | reportada no boot / `3.506.176 B` |

- **Configuração dinâmica (`/littlefs/ocr_config.json`):** `image_height`, `max_width`, `output_stride` (`time_steps = ceil(max_width / output_stride)`), `index_to_char`, `blank_index`, `normalize_mean` e `normalize_std`.
- **Mapa de índices do detector (strides 8, 16, 32):** `cls = {2, 1, 5}`, `bbox = {8, 0, 7}`, `obj = {3, 6, 4}`.
- **Limiar / NMS:** `score >= 0.25`, `IoU = 0.45`, `pre_nms_topk = 1000`, até `256` detecções.
- **Operadores (`MicroMutableOpResolver<8>`):** `CONV_2D`, `DEPTHWISE_CONV_2D`, `PAD`, `MAX_POOL_2D`, `RESIZE_NEAREST_NEIGHBOR`, `ADD`, `MEAN`, `RESHAPE`.

## Memória (PSRAM 8 MiB) e Dual-Core

Com a redução do reconhecedor para `847,1 KiB`, ambos os FlatBuffers cabem residentes em PSRAM com folga. Para evitar fragmentação com o `s_worker_scratch` estático do `esp-nn` dual-core (`~200 KiB`), o firmware pré-aloca **uma única vez no boot** todos os buffers em PSRAM em ordem decrescente: `shared_arena` (`3.506.176 B`, `3,34 MiB`), `image_buffer` (`1.228.800 B`, `1,17 MiB`), `rec_model_buffer` (`867.432 B`, `847,1 KiB`), `det_model_buffer` (`169.896 B`, `165,9 KiB`) e buffers de pós-processamento (`~265 KiB`) — total `~5,76 MiB`, restando `~2,2 MiB` livres em PSRAM, **zero leitura de LittleFS** e **zero `malloc`/`free`** durante `POST /predict_bin`:

1. Executa `det_model_buffer` na `shared_arena` e faz decode + NMS.
2. Executa `rec_model_buffer` na mesma `shared_arena` para todos os recortes.

`esp_nn_dual_core_enable()` inicia `esp_nn_worker` no **Core 1** e `httpd` roda pinado no **Core 0** (`cfg.core_id = 0`).

## API HTTP

- `GET /`: resumo dos endpoints.
- `GET /status`: estado de inicialização, shapes (`recognizer_input_shape`, `recognizer_time_steps`, `recognizer_vocab_size`), `dual_core`, arenas medidas e heap/PSRAM livre.
- `POST /predict_bin`: recebe `1.228.800` bytes RGB `uint8` NHWC (`640×640`) e retorna JSON com tempos (`detector_load_us = 0`, `recognizer_load_us = 0`), hashes FNV-1a e `detections[]` (`x1`, `y1`, `x2`, `y2`, `score`, `text`). Detalhes em [../docs/HTTP_API.md](../docs/HTTP_API.md).

## Execução

1. Na raiz do repositório, inicialize os submódulos e aplique os patches (uma vez após clone):
   ```bash
   git submodule update --init --recursive
   ./firmware/components/apply_patches.sh
   ```
2. Configure `ssid` e `password` em `src/main.cpp` e grave firmware + LittleFS:
   ```bash
   cd firmware/esp32-s3-code-v4_dgx
   pio run -e esp32s3
   pio run -e esp32s3 -t upload
   pio run -e esp32s3 -t uploadfs
   pio device monitor -e esp32s3
   ```
3. Execute o cliente com o IP exibido no monitor serial:
   ```bash
   ESP32_IP=192.168.10.12 uv run --with numpy --with requests --with opencv-python --with matplotlib python/teste_inferencia.py
   ```
