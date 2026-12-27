# Documentação do Firmware (ESP32-S3)

| Versão | Modelos e gravação |
|---|---|
| [v5 — guia, benchmarks e letterbox](../esp32-s3-code-v5_ppocrv6/README.md) | YuNet-N INT8 em TFLite Micro e PP-OCRv6 W16A16 em ESP-DL. Modelos incorporados à aplicação, sem `uploadfs`. |
| [v4 DGX](../esp32-s3-code-v4_dgx/README.md) | YuNet-N e MobileNetV2 48×384 em INT8, com modelos e configuração no LittleFS. |
| [Original](../esp32-s3-code/README.md) | YuNet-N e MobileNetV2 48×1352 em INT8, com modelos e configuração no LittleFS. |

O [experimento ESP-DL](../../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/README.md) documenta a geração do reconhecedor da v5. O Quickstart e o Model Card abaixo descrevem a aplicação Full INT8 original.

| Guia | Uso |
| --- | --- |
| [Quickstart](QUICKSTART.md) | Inicializar submódulos, aplicar patches, compilar e gravar firmware + LittleFS |
| [Model card](MODEL_CARD.md) | Contratos de entrada/saída, quantização e operadores dos modelos OCR INT8 |
| [Porting guide](PORTING_GUIDE.md) | Reutilizar `firmware/components/` com TFLite Micro `v1.4.4` e ESP-NN |
| [Provenance](PROVENANCE.md) | Versões/commits dos submódulos e patches versionados |
| [TFLite Micro debugging playbook](TFLM_DEBUG_PLAYBOOK.md) | Comparar saída host vs. ESP32-S3 e isolar divergências de operadores |
| [HTTP API](HTTP_API.md) | Contrato de `GET /status` e `POST /predict_bin` (payload RGB `640×640` e resposta JSON OCR) |

[README do repositório](../../README.md) · [README da aplicação ESP32-S3](../esp32-s3-code/README.md)
