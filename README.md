# OCR-Wolosky

Experimentos de **OCR em dois estágios** — **detecção de regiões de texto** com **YuNet-N** e **reconhecimento de palavras** com **MobileNetV2 + Conv1d + CTC** — desenvolvidos em **PyTorch** e portados para **TensorFlow/Keras** com exportação para **TFLite (FP32 e INT8)**.

Os dois modelos são treinados separadamente e integrados na etapa de inferência.

## Organização

```text
OCR-Wolosky/
├── AGENTS.md
├── README.md
├── .gitignore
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
└── tensorflow_ocr/                         # TensorFlow/Keras + exportação TFLite
    ├── TF_Yunet_OCR_v1/                    # teste local interrompido
    ├── TF_Yunet_OCR_v2_dgx/                # detector treinado + TFLite FP32/INT8
    ├── TF_ocr_wolosky_textocr_facebook_v1/ # teste local interrompido
    └── TF_ocr_wolosky_textocr_facebook_v2_dgx/ # pronto para treino/exportação na DGX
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

- [TF_Yunet_OCR_v1.ipynb](tensorflow_ocr/TF_Yunet_OCR_v1/TF_Yunet_OCR_v1.ipynb): teste local interrompido no início do treino.
- [TF_Yunet_OCR_v2_dgx.ipynb](tensorflow_ocr/TF_Yunet_OCR_v2_dgx/TF_Yunet_OCR_v2_dgx.ipynb): treino completo na DGX (10 épocas, 75.622 parâmetros, `val_loss = 4,1099`), pesos salvos em [best_yunet_n_detector.weights.h5](tensorflow_ocr/TF_Yunet_OCR_v2_dgx/best_yunet_n_detector.weights.h5) e modelos TFLite exportados e validados:

| Artefato TFLite | Tamanho | I/O | `mAP@50-95` ↑ | `mAP@50` ↑ | `mAP@75` ↑ |
|---|---:|---|---:|---:|---:|
| [yunet_n_detector_fp32.tflite](tensorflow_ocr/TF_Yunet_OCR_v2_dgx/yunet_n_detector_fp32.tflite) | 317,3 KiB | `float32` | 0,1744 | 0,4428 | 0,1069 |
| [yunet_n_detector_int8.tflite](tensorflow_ocr/TF_Yunet_OCR_v2_dgx/yunet_n_detector_int8.tflite) | 165,9 KiB | `int8` | 0,1723 | 0,4395 | 0,1032 |

O pós-processamento (decodificação das âncoras/grid e NMS) fica fora do grafo TFLite.

### Reconhecedor MobileNetV2 + CTC (Em andamento)

- [TF_ocr_wolosky_textocr_facebook_v1.ipynb](tensorflow_ocr/TF_ocr_wolosky_textocr_facebook_v1/TF_ocr_wolosky_textocr_facebook_v1.ipynb): teste local interrompido no início do treino.
- [TF_ocr_wolosky_textocr_facebook_v2_dgx.ipynb](tensorflow_ocr/TF_ocr_wolosky_textocr_facebook_v2_dgx/TF_ocr_wolosky_textocr_facebook_v2_dgx.ipynb): implementação completa (treino OneCycle com AdamW separado para backbone e cabeça, avaliação CER/acerto exato e exportação TFLite FP32/INT8 com entrada NHWC `(1, 48, 1352, 3)` e saída `(1, 43, vocabulário)`), **aguardando execução na DGX**.

## Execução

### Dependências principais

- **Reconhecimento (PyTorch):** Jupyter, `torch`, `torchvision`, `timm`, `pillow`, `numpy`, `matplotlib`, `rapidfuzz`, `tqdm` (inferência dispensa `rapidfuzz` e `tqdm`).
- **Detecção (PyTorch):** Jupyter, `torch`, `torchvision`, `pillow`, `numpy`, `matplotlib`, `tqdm`, `albumentations`, `tensorboard`, `torchmetrics`, `faster-coco-eval`.
- **TensorFlow / TFLite:** Jupyter, `tensorflow` (testado em TF 2.18 GPU), `pillow`, `numpy`, `matplotlib`, `tqdm`, `albumentations`, `rapidfuzz`, `faster-coco-eval`.

### Passo a passo

1. **Datasets (apenas para treinamento):** execute [dataset-text-ocr/download_dataset.ipynb](dataset-text-ocr/download_dataset.ipynb) ajustando o diretório de destino. Os datasets (~16 GB) não são versionados no Git.
2. **Ajuste de caminhos:** antes de treinar, atualize `PATH` ou `DATASET_ROOT` no notebook escolhido para apontar para o caminho local/contêiner do dataset.
3. **Inferência pronta (PyTorch):** os checkpoints essenciais estão em `teste_inferencia_torch/weights/`. Abra [teste_inferencia_torch/yunet_det_recog_mobilenet.ipynb](teste_inferencia_torch/yunet_det_recog_mobilenet.ipynb) a partir da pasta `teste_inferencia_torch/` e execute as células em ordem.
4. **Artefatos no Git:** o `.gitignore` exclui datasets, logs do TensorBoard (`runs/`), `.ipynb_checkpoints/`, checkpoints redundantes de treinamento (`last_ocr.pt` etc.) e imagens pesadas `val_detections_threshold_*.png`, mantendo versionados apenas os pesos essenciais de inferência (`teste_inferencia_torch/weights/*.pt`), os pesos finais do detector TensorFlow (`best_yunet_n_detector.weights.h5`) e os modelos `.tflite`.
