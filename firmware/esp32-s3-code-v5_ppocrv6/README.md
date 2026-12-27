# ESP32-S3 v5 — YuNet-N INT8 + PP-OCRv6 Tiny Rec W16A16

O ESP32-S3 N16R8 recebe uma imagem RGB por HTTP, detecta palavras com YuNet-N (TFLite Micro e ESP-NN dual-core) e reconhece cada recorte com PP-OCRv6 (ESP-DL 3.3.18). O [cliente Python](python/teste_inferencia.py) ordena as palavras por linha e grava as imagens anotadas em `python/results/`.

## Gravação

Na raiz do repositório, entre na pasta da v5. Confira `ssid` e `password` em [src/main.cpp](src/main.cpp). O projeto usa os componentes locais `../components/esp-nn` e `../components/tflite-lib` com os mesmos patches da v4.

```bash
cd firmware/esp32-s3-code-v5_ppocrv6
pio run -e esp32s3 -t clean
pio run -e esp32s3 -t upload
pio device monitor -b 115200
```

O assembler incorpora `data/yunet_n_detector_int8.tflite`, `data/recognizer.espdl` e `data/ctc.bin` na aplicação. Dispensa `uploadfs`. Repita a limpeza do build ao trocar os modelos.

Se os dois arquivos do reconhecedor já foram gerados na etapa isolada, reutilize-os. Se estiverem ausentes, execute o comando abaixo antes da compilação. Ele usa os artefatos e a calibração do [experimento W16A16](../../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/README.md).

```bash
../../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/venv/bin/python python/prepare_test.py
```

Se o CMake indicar `No module named 'yaml'`, instale PyYAML no Python do ESP-IDF indicado pelo log. Neste ambiente o comando é `uv pip install --python ~/.platformio/penv/.espidf-5.5.0/bin/python PyYAML`.

## Teste por Wi-Fi

Em outro terminal na pasta da v5, substitua o IP pelo endereço exibido na serial após a conexão. Aguarde a mensagem de início do servidor.

```bash
export ESP32_IP=192.168.10.7
curl "http://$ESP32_IP/status"
uv run --with numpy --with requests --with opencv-python --with matplotlib python/teste_inferencia.py
```

- `GET /status` informa inicialização, dimensões dos tensores, memória e estado dual-core do detector.
- `POST /predict_bin` recebe exatamente 1.228.800 bytes RGB uint8 (640×640×3), sem cabeçalho de imagem. Retorna JSON com tempos, hashes, memória e `detections[]` contendo `x1`, `y1`, `x2`, `y2`, `score` do detector e `text`. As coordenadas estão na escala de 640×640.

## Execução na placa

Os modelos são inicializados no boot e reutilizados em requisições sequenciais. O detector usa uma arena de 3.506.176 bytes e pesos em PSRAM. O ESP-DL mantém os pesos do reconhecedor na flash. Os campos de arena do reconhecedor informam o tamanho alocado pelo ESP-DL para os tensores variáveis.

Para cada caixa, a placa redimensiona o recorte para altura 48 e largura proporcional limitada a 320, converte RGB para BGR, normaliza em INT16 (expoente −14) e completa a direita com zeros. A saída de 40 passos e 6.906 classes passa por CTC guloso. `recognizer_inference_us` inclui o preparo e a decodificação de todas as palavras.

No teste isolado anterior, a placa e o simulador transcreveram `tudo`. A primeira inferência levou 903.383 µs e o CTC levou 17.301 µs, com entrada preparada no PC. A latência e a memória da integração HTTP ainda precisam ser medidas em hardware.
