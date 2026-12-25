# Documentação do Firmware (ESP32-S3)

| Guia | Uso |
| --- | --- |
| [Quickstart](QUICKSTART.md) | Inicializar submódulos, aplicar patches, compilar e gravar firmware + LittleFS |
| [Model card](MODEL_CARD.md) | Contratos de entrada/saída, quantização e operadores dos modelos OCR INT8 |
| [Porting guide](PORTING_GUIDE.md) | Reutilizar `firmware/components/` com TFLite Micro `v1.4.4` e ESP-NN |
| [Provenance](PROVENANCE.md) | Versões/commits dos submódulos e patches versionados |
| [TFLite Micro debugging playbook](TFLM_DEBUG_PLAYBOOK.md) | Comparar saída host vs. ESP32-S3 e isolar divergências de operadores |
| [HTTP API](HTTP_API.md) | Contrato de `GET /status` e `POST /predict_bin` (payload RGB `640×640` e resposta JSON OCR) |

[README do repositório](../../README.md) · [README da aplicação ESP32-S3](../esp32-s3-code/README.md)
