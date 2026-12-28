# Documentação do Firmware (ESP32-S3)

| Versão | Modelos e gravação |
|---|---|
| [v7 — Indra Tiny por HTTP](../esp32-s3-code-v7_indra_ocr/README.md) | [DET e REC W16A16](../../experimentos_esp_dl/indra_tiny/README.md) residentes em ESP-DL. GRAY8 512×512, 262.144 bytes por POST. Modelos incorporados, sem `uploadfs`. |
| [v6 — OCR por HTTP](../esp32-s3-code-v6_ppocrv6/README.md) | PP-OCRv6 Tiny Det W8A8 e Rec W16A16 residentes em ESP-DL. RGB888 512×512, resposta JSON e caixas orientadas. HTTP testado em oito imagens, sem `uploadfs`. |
| [v5 — guia, benchmarks e letterbox](../esp32-s3-code-v5_ppocrv6/README.md) | YuNet-N INT8 em TFLite Micro e PP-OCRv6 W16A16 em ESP-DL. Modelos incorporados à aplicação, sem `uploadfs`. |
| [v4 DGX](../esp32-s3-code-v4_dgx/README.md) | YuNet-N e MobileNetV2 48×384 em INT8, com modelos e configuração no LittleFS. |
| [Original](../esp32-s3-code/README.md) | YuNet-N e MobileNetV2 48×1352 em INT8, com modelos e configuração no LittleFS. |

Consulte a exportação do [detector da v6](../../experimentos_esp_dl/PP-OCRv6_tiny_det_onnx/README.md) e do [reconhecedor compartilhado pelas versões v5 e v6](../../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/README.md). O Quickstart e o Model Card abaixo descrevem a aplicação Full INT8 original.

| Guia | Uso |
| --- | --- |
| [Quickstart](QUICKSTART.md) | Inicializar submódulos, aplicar patches, compilar e gravar firmware + LittleFS |
| [Model card](MODEL_CARD.md) | Contratos de entrada/saída, quantização e operadores dos modelos OCR INT8 |
| [Porting guide](PORTING_GUIDE.md) | Reutilizar `firmware/components/` com TFLite Micro `v1.4.4` e ESP-NN |
| [Provenance](PROVENANCE.md) | Versões/commits dos submódulos e patches versionados |
| [TFLite Micro debugging playbook](TFLM_DEBUG_PLAYBOOK.md) | Comparar saída host vs. ESP32-S3 e isolar divergências de operadores |
| [HTTP API](HTTP_API.md) | Contrato de `GET /status` e `POST /predict_bin` (payload RGB `640×640` e resposta JSON OCR) |

[README do repositório](../../README.md) · [README da aplicação ESP32-S3](../esp32-s3-code/README.md)
