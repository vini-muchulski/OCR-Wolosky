# OCR-Wolosky

O projeto implementa **OCR em dois estágios**. Um detector localiza palavras ou linhas e um reconhecedor com decodificação CTC transcreve cada recorte. Os experimentos incluem PyTorch, TensorFlow/Keras, TFLite e ESP-DL.

A [v7](firmware/esp32-s3-code-v7_indra_ocr/README.md) executa Indra Tiny W16A16 no ESP32-S3 e recebe imagens em escala de cinza por HTTP. A [v6](firmware/esp32-s3-code-v6_ppocrv6/README.md) usa PP-OCRv6 Tiny Det e Rec com entrada RGB 512×512. A [v5](firmware/esp32-s3-code-v5_ppocrv6/README.md) é a referência HTTP validada em 640×640 com YuNet-N INT8 e PP-OCRv6 Tiny Rec W16A16. A [v4](firmware/esp32-s3-code-v4_dgx/README.md) usa MobileNetV2 INT8 como reconhecedor de referência.

## Organização

```text
OCR-Wolosky/
├── AGENTS.md
├── README.md
├── .gitignore
├── docs/
│   └── OPTIMIZE_BATCH.md                   # guia de otimização (batch, steps, precisão)
├── dataset-text-ocr/
│   ├── download_dataset.ipynb
│   ├── textocr_official_facebook/          # ignorado no Git (baixar via notebook)
│   └── textocr_yolo_labels/                # ignorado no Git (gerado nos notebooks)
├── ocr-wolosky-initial/                    # PyTorch — reconhecimento (HuggingFace)
│   ├── ocr-wolosky-v1/
│   ├── ocr-wolosky-v2/
│   └── ocr-wolosky-v3/
├── ocr-wolosky-textocr-facebook/           # PyTorch — reconhecimento (TextOCR oficial)
│   └── ocr-wolosky-textocr-facebook-v1/
├── ocr_Yunet/                              # PyTorch — detecção de texto (YuNet-N)
│   ├── ocr_Yunet_v0_local/
│   └── ocr_Yunet_v1_dgx/
├── teste_inferencia_torch/                 # PyTorch — inferência isolada e integrada
│   ├── main.ipynb                          # reconhecimento (v2) em recortes manuais
│   ├── ocr-wolosky-textocr-facebook.ipynb  # reconhecimento (TextOCR v1) em recortes manuais
│   ├── yunet_inference.ipynb               # detecção YuNet-N em imagens inteiras
│   ├── yunet_det_recog_mobilenet.ipynb     # pipeline completo (YuNet-N + MobileNetV2)
│   ├── yunet_utils/
│   ├── texto/                              # imagens inteiras de teste
│   ├── texto_recortado/                    # imagens para testes com recortes manuais
│   └── weights/
│       ├── best_yunet_n_detector_ocr_Yunet_v1_dgx.pt
│       ├── ocr-wolosky-textocr-facebook-v1.pt
│       └── ocr-wolosky-v2-best_ocr.pt
├── teste_inferencia_tflite/                # TFLite — inferência ponta a ponta (Full INT8 / FP32)
│   ├── teste_inferencia_tflite.py          # detector + reconhecedor + auditoria Full INT8
│   └── weights/
│       ├── yunet_n_detector_{int8,fp32}.tflite
│       ├── ocr_recognizer_{int8,fp32}.tflite
│       └── ocr_config.json
├── experimentos_esp_dl/
│   ├── PP-OCRv6_tiny_det_onnx/             # detector W8A8 e comparação com YuNet-N
│   ├── PP-OCRv6_tiny_rec_onnx/             # exportação, calibração e avaliação no TextOCR
│   └── indra_tiny/                         # Indra Tiny DET e REC W16A16
├── firmware/                               # ESP32-S3 (ESP-IDF / PlatformIO, TFLM, ESP-NN e ESP-DL)
│   ├── components/                         # submódulos (tflite-lib, esp-nn, esp_littlefs) + patches + apply_patches.sh
│   ├── docs/                               # quickstart, model card, HTTP API, provenance, porting guide
│   ├── esp32-s3-code/                      # firmware OCR Full INT8 original
│   ├── esp32-s3-code-v4_dgx/               # YuNet-N INT8 + MobileNetV2 v4 INT8
│   ├── esp32-s3-code-v5_ppocrv6/           # YuNet-N INT8 + PP-OCRv6 W16A16 por HTTP
│   ├── esp32-s3-code-v6_ppocrv6/           # PP-OCRv6 Det W8A8 + Rec W16A16 por HTTP
│   └── esp32-s3-code-v7_indra_ocr/         # Indra Tiny por HTTP em GRAY8
└── tensorflow_ocr/                         # TensorFlow/Keras + exportação TFLite
    ├── local/
    │   ├── TF_Yunet_OCR_v1/                        # teste local interrompido
    │   ├── TF_ocr_wolosky_textocr_facebook_v1/     # épocas 1–5 (BF16, RTX 3090) + checks/
    │   ├── TF_ocr_wolosky_textocr_facebook_v1.1/   # épocas 6–10 (FP32+TF32) + TFLite validado
    │   └── TF_ocr_wolosky_textocr_facebook_v1.2/   # épocas 11–15 (FP32+TF32, INT8 com 38,55% CER)
    └── dgx/
        ├── TF_Yunet_OCR_v2_dgx/                    # detector treinado + TFLite FP32/INT8
        ├── TF_ocr_wolosky_textocr_facebook_v2_dgx/ # interrompido na ép. 12 (ES durante warmup)
        ├── TF_ocr_wolosky_textocr_facebook_v3_dgx/ # 40 épocas (FP32 29,75% CER; INT8 41,91% CER)
        ├── TF_ocr_wolosky_textocr_facebook_v3.1_dgx_qat/ # +5 épocas QAT nativo (melhor FP32: 29,61% CER; INT8 39,01% CER)
        └── TF_ocr_wolosky_textocr_facebook_v4_dgx/ # MobileNetV2 s16 (block_12_add), 48×384, 122 classes
```

## Datasets

### MiXaiLL76/TextOCR_OCR

Os experimentos de `ocr-wolosky-initial/` utilizam [MiXaiLL76/TextOCR_OCR](https://huggingface.co/datasets/MiXaiLL76/TextOCR_OCR), organizado em `train`, `val` e `test`, com imagens PNG RGB e transcrições em `labels.jsonl`.

| Conjunto | Imagens na preparação |
|---|---:|
| Treino | 82.201 |
| Validação | 9.172 |
| Teste | 14.669 |

O teste publicado é preservado. Aproximadamente 10% do treino é reservado para validação por hash do conteúdo RGB (seed 42); isso não garante separação por fotografia original. O vocabulário usa apenas o treino, preservando caixa, pontuação e Unicode.

### TextOCR oficial

O [notebook de download](dataset-text-ocr/download_dataset.ipynb) baixa o [TextOCR oficial](https://textvqa.org/textocr/dataset/) em `dataset-text-ocr/textocr_official_facebook/`.

| Conjunto | Imagens | Anotações de regiões |
|---|---:|---:|
| Treino | 21.778 | 1.052.354 |
| Validação | 3.124 | 149.985 |
| Teste | 3.232 | Sem anotações públicas |

Os arquivos `TextOCR_0.1_train.json` e `TextOCR_0.1_val.json` referenciam imagens em `train_images/`. O campo `file_name` usa `train/<arquivo>`; o código resolve o arquivo pelo nome dentro de `train_images/`.

- **Reconhecimento:** recorta as palavras pelas caixas, exclui transcrições vazias ou `"."` e verifica compatibilidade com CTC. O treinamento registrado usou **714.768** recortes de treino e **107.802** de validação.
- **Detecção:** utiliza as imagens completas e todas as caixas válidas, incluindo regiões `"."`. Os labels YOLO são gerados automaticamente em `dataset-text-ocr/textocr_yolo_labels/train/` e `val/`, preservando os conjuntos oficiais.

O conjunto de teste oficial não possui anotações públicas e não é usado para métricas supervisionadas.

## Reconhecimento de palavras (PyTorch)

### Experimentos iniciais (`MiXaiLL76/TextOCR_OCR`)

- **v1 e v2:** MobileNetV2 pré-treinada (`timm`), média na altura do mapa de características e cabeça `Conv1d`, com **1.966.709 parâmetros**. Pré-processamento preserva a proporção com padding branco em tela RGB de **48 × 1.352 pixels** (`output_stride = 32`, 43 passos temporais).
- **v3:** larguras variáveis, lotes agrupados por largura, augmentation, BiLSTM e estatísticas de BatchNorm fixas, com **2.813.173 parâmetros** (2.552 exemplos de treino excluídos por incompatibilidade CTC, restando 79.649).

| Experimento | Melhor CER de validação ↓ | CER de teste ↓ | Acerto exato no teste ↑ |
|---|---:|---:|---:|
| [v1](ocr-wolosky-initial/ocr-wolosky-v1/ocr-wolosky-v1.ipynb) | 44,09% | 44,89% | 27,96% |
| [v2](ocr-wolosky-initial/ocr-wolosky-v2/ocr-wolosky-v2.ipynb) | **37,85%** | **38,83%** | **33,96%** |
| [v3](ocr-wolosky-initial/ocr-wolosky-v3/ocr-wolosky-v3.ipynb) | 53,55% | 54,28% | 17,99% |

A avaliação usa decodificação CTC gulosa, CER agregado e acerto exato, sem normalizar caixa ou pontuação. A **v2** é a referência dessa fase.

### TextOCR oficial — Facebook v1

O notebook [ocr-wolosky-textocr-facebook-v1.ipynb](ocr-wolosky-textocr-facebook/ocr-wolosky-textocr-facebook-v1/ocr-wolosky-textocr-facebook-v1.ipynb) mantém a arquitetura MobileNetV2 + Conv1d + CTC (entrada **48 × 1.352**) treinada nos recortes do TextOCR oficial.

| Checkpoint de inferência | Época salva | Saídas (c/ símbolos especiais) | CER de validação ↓ | Acerto exato na validação ↑ |
|---|---:|---:|---:|---:|
| `ocr-wolosky-v2-best_ocr.pt` | 36 | 501 | 37,85% | 35,72% |
| `ocr-wolosky-textocr-facebook-v1.pt` | 10 | 902 | **27,12%** | **55,58%** |

> Os dois checkpoints usam vocabulários e conjuntos de validação distintos; a tabela resume o desempenho no conjunto de cada experimento.

## Detecção de regiões de texto (PyTorch — YuNet-N)

Os notebooks em `ocr_Yunet/` treinam o detector **YuNet-N** (**75.622 parâmetros**), classe única `text`, entrada **640 × 640 pixels**, caixas retangulares alinhadas aos eixos, atribuição SimOTA e EIoU loss, por 10 épocas (`AdamW` + `CosineAnnealingLR`).

A validação usa limiar de confiança `0.05`, NMS IoU `0.45`, até 10.000 candidatos pré-NMS e até 3.000 detecções por imagem. As métricas de caixas retangulares não equivalem à avaliação oficial por polígonos do TextOCR.

| Experimento | Avaliação mAP | Épocas | Melhor `val_loss` ↓ | Melhor `mAP@50` ↑ | Melhor `mAP@50-95` ↑ |
|---|---|---:|---:|---:|---:|
| [ocr_Yunet_v0_local](ocr_Yunet/ocr_Yunet_v0_local/ocr_Yunet_v0.ipynb) | TorchMetrics + `faster_coco_eval` | 10 | 4,0987 | **0,4473** | **0,1788** |
| [ocr_Yunet_v1_dgx](ocr_Yunet/ocr_Yunet_v1_dgx/ocr_Yunet_v1.ipynb) | Implementação anterior (apenas `mAP@50`) | 10 | 4,1258 | 0,4457 | — |

Os artefatos de cada treino incluem `metrics.csv`, `loss_curve.png`, `map50_curve.png` e o checkpoint `best_yunet_n_detector.pt` (selecionado pelo maior `mAP@50`).

## Inferência em PyTorch (`teste_inferencia_torch/`)

| Notebook | Função | Checkpoint(s) em `teste_inferencia_torch/weights/` | Entrada |
|---|---|---|---|
| [main.ipynb](teste_inferencia_torch/main.ipynb) | Reconhecimento isolado (v2) | `ocr-wolosky-v2-best_ocr.pt` | `texto_recortado/` + `WORD_BOXES` |
| [ocr-wolosky-textocr-facebook.ipynb](teste_inferencia_torch/ocr-wolosky-textocr-facebook.ipynb) | Reconhecimento isolado (TextOCR v1) | `ocr-wolosky-textocr-facebook-v1.pt` | `texto_recortado/` + `WORD_BOXES` |
| [yunet_inference.ipynb](teste_inferencia_torch/yunet_inference.ipynb) | Detecção isolada (YuNet-N) | `best_yunet_n_detector_ocr_Yunet_v1_dgx.pt` | `texto/` |
| [yunet_det_recog_mobilenet.ipynb](teste_inferencia_torch/yunet_det_recog_mobilenet.ipynb) | **Pipeline integrado (detecção + leitura)** | `best_yunet_n_detector_ocr_Yunet_v1_dgx.pt` + `ocr-wolosky-textocr-facebook-v1.pt` | `texto/` |

O pipeline integrado ([yunet_det_recog_mobilenet.ipynb](teste_inferencia_torch/yunet_det_recog_mobilenet.ipynb)) detecta as regiões com YuNet-N (`SCORE_THRESHOLD = 0.25`, `NMS_IOU_THRESHOLD = 0.45`), recorta cada palavra na imagem original, executa o reconhecedor MobileNetV2 com decodificação CTC gulosa e agrupa/ordena as palavras por linhas de leitura.

## Port para TensorFlow e TFLite (`tensorflow_ocr/`)

O port em TensorFlow/Keras replica as arquiteturas YuNet-N e MobileNetV2 + CTC com exportação para **TFLite FP32 e full INT8** (calibrado com amostras representativas do treino).

### Detector YuNet-N (Concluído)

- [TF_Yunet_OCR_v1.ipynb](tensorflow_ocr/local/TF_Yunet_OCR_v1/TF_Yunet_OCR_v1.ipynb): teste local interrompido no início do treino.
- [TF_Yunet_OCR_v2_dgx.ipynb](tensorflow_ocr/dgx/TF_Yunet_OCR_v2_dgx/TF_Yunet_OCR_v2_dgx.ipynb): treino completo na DGX (10 épocas, 75.622 parâmetros, `val_loss = 4,1099`), pesos salvos em [best_yunet_n_detector.weights.h5](tensorflow_ocr/dgx/TF_Yunet_OCR_v2_dgx/best_yunet_n_detector.weights.h5) e modelos TFLite exportados e validados:

| Artefato TFLite | Tamanho | I/O | `mAP@50-95` ↑ | `mAP@50` ↑ | `mAP@75` ↑ |
|---|---:|---|---:|---:|---:|
| [yunet_n_detector_fp32.tflite](tensorflow_ocr/dgx/TF_Yunet_OCR_v2_dgx/yunet_n_detector_fp32.tflite) | 317,3 KiB | `float32` | 0,1744 | 0,4428 | 0,1069 |
| [yunet_n_detector_int8.tflite](tensorflow_ocr/dgx/TF_Yunet_OCR_v2_dgx/yunet_n_detector_int8.tflite) | 165,9 KiB | `int8` | 0,1723 | 0,4395 | 0,1032 |

O pós-processamento (decodificação das âncoras/grid e NMS) fica fora do grafo TFLite.

### Reconhecedor MobileNetV2 + CTC

- **[v1](tensorflow_ocr/local/TF_ocr_wolosky_textocr_facebook_v1/TF_ocr_wolosky_textocr_facebook_v1.ipynb) (Épocas 1–5, RTX 3090):** `BATCH_SIZE = 64`, `LR = 2e-3`, `mixed_bfloat16`, XLA e pipeline agrupado (`uint8`), 902 classes. [check_tflite_parity.py](tensorflow_ocr/local/TF_ocr_wolosky_textocr_facebook_v1/checks/check_tflite_parity.py) confirmou desvio nas 53 `BatchNorm` ao exportar `mixed_bfloat16 → float32`.
- **[v1.1](tensorflow_ocr/local/TF_ocr_wolosky_textocr_facebook_v1.1/TF_ocr_wolosky_textocr_facebook_v1.1.ipynb) e [v1.2](tensorflow_ocr/local/TF_ocr_wolosky_textocr_facebook_v1.2/TF_ocr_wolosky_textocr_facebook_v1.2.ipynb) (Épocas 6–15, RTX 3090):** continuações em **`float32` + TF32** com paridade exata Keras/TFLite FP32; o firmware original em `firmware/esp32-s3-code/data/` usou a **`v1.2`** Full INT8 (`38,55% CER` / `40,99% acc`).
- **[v2_dgx](tensorflow_ocr/dgx/TF_ocr_wolosky_textocr_facebook_v2_dgx/TF_ocr_wolosky_textocr_facebook_v2_dgx.ipynb) (H100):** `EPOCHS = 40`, `PATIENCE_ES = 4`, `LR = 2e-3`, warmup 30% (12 épocas) — interrompido pelo early stopping na época 12 antes do cosine decay (melhor época 8: `43,28% CER`).
- **[v3_dgx](tensorflow_ocr/dgx/TF_ocr_wolosky_textocr_facebook_v3_dgx/TF_ocr_wolosky_textocr_facebook_v3_dgx.ipynb) (H100, 40 épocas):** `BASE_LR = 5e-4` (`LR = 1e-3`), warmup 10% com guarda no early stopping. Atingiu `29,75% CER` / `51,88% acc` em FP32 (paridade exata), mas o INT8 degradou (`41,91% CER`) por overconfidence na `head_conv_2` (`range = [-715,5, 0,0]`, `scale = 2,81`, `zp = 127`).
- **[v3.1_dgx_qat](tensorflow_ocr/dgx/TF_ocr_wolosky_textocr_facebook_v3.1_dgx_qat/TF_ocr_wolosky_textocr_facebook_v3.1_dgx_qat.ipynb) (H100, +5 épocas QAT nativo Keras 3):** fine-tuning com FakeQuant 8-bit STE + `LOGIT_L2 = 1e-4` a partir do checkpoint da `v3_dgx`. Gerou o **melhor FP32** (`29,61% CER` / `52,00% acc`) e cortou o range dos logits pela metade (`[-363,5, 0,0]`, INT8 `39,01% CER` / `37,28% acc`).
- **[v4_dgx](tensorflow_ocr/dgx/TF_ocr_wolosky_textocr_facebook_v4_dgx/TF_ocr_wolosky_textocr_facebook_v4_dgx.ipynb)** foi integrada ao [firmware v4](firmware/esp32-s3-code-v4_dgx/README.md). Usa `MobileNetV2 α=1.0` truncada em `block_12_add` (`output_stride = 16`), entrada `48×384` (24 passos CTC), 122 classes, `ReLU6` na cabeça, `LOGIT_L2 = 1e-4`, `B = 128` e `CALIBRATION_SAMPLES = 2000`.

| Experimento | `TF / TFLite FP32` (Loss / CER ↓ / Acc ↑) | `TFLite INT8` (Loss / CER ↓ / Acc ↑) | Logits INT8 (`scale` / `zp`) |
|---|---|---|---|
| `v1` (5 ép., `BF16`) | `1,4505` / `35,24%` / `45,52%` *(TFLite FP32: `5,9138` / `36,57%`)* | `3,8881` / `40,32%` / `39,36%` | — |
| `v1.1` (10 ép., `FP32+TF32`) | `1,3958` / `33,23%` / `47,90%` | `1,8396` / `39,39%` / `40,01%` | `1,33` / `121` |
| **`v1.2` (15 ép., `FP32+TF32`)** | `1,4040` / `32,78%` / `48,43%` | **`4,3547` / `38,55%` / `40,99%`** | **`1,50` / `122`** |
| `v2_dgx` (ES ép. 12, melhor 8) | `8,5612` / `43,28%` / `35,18%` *(Keras)* | — | — |
| `v3_dgx` (40 ép., `FP32+TF32`) | `1,6386` / `29,75%` / `51,88%` | `2,8330` / `41,91%` / `34,98%` | `2,81` / `127` |
| **`v3.1_dgx_qat` (+5 ép. QAT)** | **`22,2229` / `29,61%` / `52,00%`** *(QAT sim: `30,12%` / `51,64%`)* | `9,4741` / `39,01%` / `37,28%` | `1,43` / `127` |

## Firmware ESP32-S3 (`firmware/`)

### v7 — Indra Tiny em ESP-DL

O [detector e o reconhecedor W16A16](experimentos_esp_dl/indra_tiny/README.md) permanecem carregados nos 8 MiB de PSRAM. O cliente envia uma imagem GRAY8 512×512 e a placa detecta e transcreve as linhas.

No [teste HTTP da v7](firmware/esp32-s3-code-v7_indra_ocr/README.md#resultados-na-placa), seis das oito imagens tiveram transcrição exata após normalização. O CER global foi **1,08%** e o WER **5,34%**. A média de **7,190 s por imagem** exclui a transferência HTTP. O conjunto local é pequeno e difere da avaliação de palavras no TextOCR.

### v6 — PP-OCRv6 Tiny Det e Rec em ESP-DL

Na [v6](firmware/esp32-s3-code-v6_ppocrv6/README.md), o [detector W8A8](experimentos_esp_dl/PP-OCRv6_tiny_det_onnx/README.md) opera em 512×512. O ESP32-S3 extrai regiões orientadas e envia cada uma ao reconhecedor W16A16. Os dois modelos permanecem carregados nos 8 MiB de PSRAM, com pesos na flash.

No teste offline de `email.jpeg`, a v6 processou quatro linhas em **7,495 s**. A v5 com NMS 0,35 e sem margens processou 16 palavras em **15,902 s**, excluindo a recepção HTTP. A v6 foi 2,12× mais rápida nessa imagem, mas acrescentou um `l` ao final de `Abração`. Depois, a v6 processou as oito imagens por HTTP com divisão adaptativa de linhas.

### v5 — YuNet-N INT8 e PP-OCRv6 W16A16

- **Reconhecimento isolado no PC.** Nos [1.000 recortes comuns do TextOCR](experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/README.md), a v4 INT8 obteve 30,46% de CER e 50,50% de acerto exato. O PP-OCRv6 W16A16 simulado no ESP-PPQ obteve 24,75% e 58,70%, respectivamente.
- **Integração em hardware.** A [v5](firmware/esp32-s3-code-v5_ppocrv6/README.md) executa o detector em TFLite Micro e o reconhecedor em ESP-DL 3.3.18. Com `MULTI_CORE` e letterbox, o reconhecimento levou em média 815,0 ms por recorte nas 226 caixas das oito imagens de teste. A análise visual identificou ganhos em textos panorâmicos e duplicações em algumas palavras.

### Firmware Full INT8 original

O projeto em [firmware/esp32-s3-code/](firmware/esp32-s3-code/README.md) executa o pipeline OCR completo **Full INT8** no **ESP32-S3 N16R8** (16 MB Flash, 8 MB PSRAM) com **TFLite Micro `v1.4.4`** e **ESP-NN dual-core**, carregando `yunet_n_detector_int8.tflite`, `ocr_recognizer_int8.tflite` e `ocr_config.json` do LittleFS de forma sequencial em PSRAM.

- Dependências gerenciadas como submódulos Git em `firmware/components/` (`tflite-lib`, `esp-nn`, `esp_littlefs`) + `./firmware/components/apply_patches.sh`.
- Validado em hardware (`email.jpeg`, 16 palavras): detector `2,66 s` (`arena 3,18 MiB`), reconhecedor `44,55 s` (`2,78 s/palavra`, `arena 2,20 MiB`), total `48,53 s` com dual-core e 0 B de vazamento em PSRAM.
- Documentação detalhada em [firmware/docs/README.md](firmware/docs/README.md).

## Inferência em TFLite (`teste_inferencia_tflite/`)

O script [teste_inferencia_tflite.py](teste_inferencia_tflite/teste_inferencia_tflite.py) executa o pipeline completo (**YuNet-N + MobileNetV2 CTC + ordenação por linhas**) usando os modelos em `teste_inferencia_tflite/weights/` com pós-processamento em **NumPy puro** (referência direta para port futuro em C/C++ para **ESP32-S3 / TFLite Micro**):

- Por padrão roda em **Full INT8** (`--precision int8`), auditando automaticamente que há **zero tensores float** nos grafos (`yunet_n_detector_int8.tflite` = 165,9 KiB; `ocr_recognizer_int8.tflite` = 2,9 MiB).
- Suporta `--precision fp32`, `--images <arquivo_ou_pasta>` e salva visualizações anotadas em `teste_inferencia_tflite/outputs/`.

## Execução

### Dependências principais

- **Reconhecimento (PyTorch):** Jupyter, `torch`, `torchvision`, `timm`, `pillow`, `numpy`, `matplotlib`, `rapidfuzz`, `tqdm` (inferência dispensa `rapidfuzz` e `tqdm`).
- **Detecção (PyTorch):** Jupyter, `torch`, `torchvision`, `pillow`, `numpy`, `matplotlib`, `tqdm`, `albumentations`, `tensorboard`, `torchmetrics`, `faster-coco-eval`.
- **TensorFlow / TFLite:** Jupyter, `tensorflow` (testado em TF 2.18 GPU), `pillow`, `numpy`, `matplotlib`, `tqdm`, `albumentations`, `rapidfuzz`, `faster-coco-eval`.

### Passo a passo

1. **Datasets (apenas para treinamento):** execute [dataset-text-ocr/download_dataset.ipynb](dataset-text-ocr/download_dataset.ipynb) ajustando o diretório de destino. Os datasets (~16 GB) não são versionados no Git.
2. **Ajuste de caminhos:** antes de treinar, atualize `PATH` ou `DATASET_ROOT` no notebook escolhido para apontar para o caminho local/contêiner do dataset.
3. **Inferência pronta (PyTorch):** os checkpoints essenciais estão em `teste_inferencia_torch/weights/`. Abra [teste_inferencia_torch/yunet_det_recog_mobilenet.ipynb](teste_inferencia_torch/yunet_det_recog_mobilenet.ipynb) a partir da pasta `teste_inferencia_torch/` e execute as células em ordem.
4. **Inferência pronta (TFLite Full INT8 / FP32):**
   ```bash
   cd teste_inferencia_tflite
   python teste_inferencia_tflite.py                  # Full INT8 (padrão)
   python teste_inferencia_tflite.py --precision fp32 # Comparação FP32
   ```
5. **Artefatos no Git:** o `.gitignore` exclui datasets, logs do TensorBoard (`runs/`), `.ipynb_checkpoints/`, checkpoints redundantes de treinamento (`last_ocr.pt` etc.) e imagens pesadas `val_detections_threshold_*.png`, mantendo versionados apenas os pesos essenciais de inferência (`teste_inferencia_torch/weights/*.pt`), os pesos finais do detector TensorFlow (`best_yunet_n_detector.weights.h5`) e os modelos `.tflite`.
