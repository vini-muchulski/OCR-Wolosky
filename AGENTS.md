# AGENTS.md

Guia técnico para agentes de código trabalhando no repositório **OCR-Wolosky**.

## Visão geral

O projeto implementa um pipeline de **OCR em dois estágios** (treinados separadamente), com implementações paralelas em **PyTorch** e **TensorFlow/Keras (+ TFLite FP32/INT8)**:

1. **Detecção de texto (`YuNet-N`):** localiza regiões de palavras (classe única `text`, caixas alinhadas aos eixos, entrada `640 × 640`, 75.622 parâmetros).
2. **Reconhecimento de palavras (`MobileNetV2 + Conv1d + CTC`):** transcreve recortes individuais de palavras (entrada RGB `48 × 1.352` com resize preservando proporção + padding branco, `output_stride = 32`, decodificação CTC gulosa).

## Mapa do repositório e estado atual

| Caminho | Stack | Papel | Status |
|---|---|---|---|
| `docs/OPTIMIZE_BATCH.md` | Docs | Guia de otimização de batch size, steps, precisão mista e pipeline de dados | Pronto |
| `dataset-text-ocr/download_dataset.ipynb` | Python/Jupyter | Download do TextOCR oficial (~16 GB, ignorado no Git) | Pronto |
| `ocr-wolosky-initial/ocr-wolosky-v{1,2,3}/` | PyTorch | Experimentos iniciais no dataset `MiXaiLL76/TextOCR_OCR` (`v2` é a melhor: 38,83% CER teste) | Concluído |
| `ocr-wolosky-textocr-facebook/ocr-wolosky-textocr-facebook-v1/` | PyTorch | Reconhecedor principal no TextOCR oficial (27,12% CER val / 55,58% acerto exato, 902 classes) | Concluído |
| `ocr_Yunet/ocr_Yunet_v0_local/` | PyTorch | Detector YuNet-N local com `faster_coco_eval` (`mAP@50 = 0,4473`, `mAP@50-95 = 0,1788`) | Concluído |
| `ocr_Yunet/ocr_Yunet_v1_dgx/` | PyTorch | Detector YuNet-N na DGX (`mAP@50 = 0,4457`, usa `YuNet_n_detect_utils.py` anterior) | Concluído |
| `teste_inferencia_torch/` | PyTorch | Inferência isolada e pipeline integrado (`yunet_det_recog_mobilenet.ipynb`) | Concluído |
| `teste_inferencia_tflite/` | TFLite/NumPy | Pipeline integrado Full INT8/FP32 (`teste_inferencia_tflite.py`) + auditoria Full INT8 (ESP32-S3) | Concluído |
| `tensorflow_ocr/TF_Yunet_OCR_v1/` | TensorFlow | Teste local do detector (interrompido) | Interrompido |
| `tensorflow_ocr/TF_Yunet_OCR_v2_dgx/` | TensorFlow/TFLite | Detector na DGX (`mAP@50 = 0,4428`) + `yunet_n_detector_{fp32,int8}.tflite` validados | Concluído |
| `tensorflow_ocr/TF_ocr_wolosky_textocr_facebook_v1/` | TensorFlow/TFLite | Treino otimizado local (épocas 1–5, `B=64`, `mixed_bfloat16`, 35,24% CER val) + `checks/check_tflite_parity.py` | Concluído |
| `tensorflow_ocr/TF_ocr_wolosky_textocr_facebook_v1.1/` | TensorFlow/TFLite | Continuação (+5 épocas, total 10, `float32 + TF32`, `LR=6e-4`): Keras/TFLite FP32 idênticos (`33,23% CER` / `47,90% acc`), INT8 `39,39% CER` | Concluído |
| `tensorflow_ocr/TF_ocr_wolosky_textocr_facebook_v1.2/` | TensorFlow/TFLite | Continuação (épocas 11–15, `float32 + TF32`): `32,78% CER` / `48,43% acc` + TFLite FP32/INT8 | Concluído |
| `tensorflow_ocr/TF_ocr_wolosky_textocr_facebook_v2_dgx/` | TensorFlow/TFLite | Notebook de treino longo + exportação TFLite na DGX (migrar otimizações da `v1.1` em `float32` + TF32) | Pendente de execução |
| `firmware/` | ESP-IDF / C++ / TFLM | Firmware ESP32-S3 N16R8 Full INT8 (YuNet-N `640×640` + MobileNetV2 CTC `48×1352`, TFLM `v1.4.4`, ESP-NN dual-core, submódulos + `apply_patches.sh`) | Validado em hardware |

## Contratos de arquitetura e pré-processamento

### Detector (`YuNet-N`)
- **Módulos:** `YuNet_n_classify.py` (bloco base), `YuNet_n_detect.py` (`YuNetBackbone`, `TFPN`, `YuNetHead`, `YuNetNDetector`, datasets e augmentations), `YuNet_n_detect_utils.py` (`SimOTAAssigner`, `eiou_loss`, `YuNetYoloCriterion`, `postprocess_yunet_outputs`, `batched_nms`, `evaluate_detection_map`).
- **Entrada:** imagem RGB redimensionada para `640 × 640` (NCHW em PyTorch; NHWC em TensorFlow/TFLite).
- **Treinamento:** 10 épocas, `BATCH_SIZE = 4`, `LR = 1e-3` -> `MIN_LR = 1e-7` (Cosine), `AdamW`. Labels YOLO em `dataset-text-ocr/textocr_yolo_labels/{train,val}` incluindo anotações `"."`.
- **Pós-processamento:**
  - Validação mAP: `score_threshold = 0.05`, `nms_iou_threshold = 0.45`, `pre_nms_topk = 10000`, até 3.000 detecções/imagem.
  - Inferência visual/pipeline: `score_threshold = 0.25`, `nms_iou_threshold = 0.45`.
- **Exportação TFLite (`TF_Yunet_OCR_v2_dgx`):**
  - `yunet_n_detector_fp32.tflite` (317,3 KiB, I/O `float32`, `mAP@50 = 0,4428`).
  - `yunet_n_detector_int8.tflite` (165,9 KiB, full quantization I/O `int8`, `mAP@50 = 0,4395`).
  - Decodificação de caixas e NMS ficam **fora** do modelo TFLite.

### Reconhecedor (`MobileNetV2 + Conv1d + CTC`)
- **Arquitetura:** backbone `MobileNetV2` (`output_stride = 32`, `alpha = 1.0`), redução por média na dimensão de altura, seguida por cabeça `Conv1d(C -> 128, k=1) -> ReLU -> Conv1d(128 -> 128, k=3, pad=1) -> ReLU -> Dropout(0.1) -> Conv1d(128 -> vocab, k=1)`.
- **Entrada:** tela RGB `48 × 1.352` (`IMG_HEIGHT = 48`, `MAX_WIDTH = 1352`), redimensionando a palavra preservando proporção e colando centralizada verticalmente à esquerda sobre fundo branco. Com `stride = 32`, produz **43 passos temporais** para CTC.
- **Filtros de dataset (TextOCR):** exclui transcrições vazias, `"."` e palavras cujo comprimento codificado excede a capacidade CTC.
- **Metadados de inferência:**
  - PyTorch: o checkpoint `.pt` armazena pesos + vocabulário (`index_to_char`), `blank_index`, dimensões e normalização (`normalize_mean`, `normalize_std`).
  - TensorFlow: salvos em `weights/best_ocr.weights.h5` + `weights/ocr_config.json`. Os arquivos TFLite (`ocr_recognizer_{fp32,int8}.tflite`) recebem NHWC `(1, 48, 1352, 3)` e retornam logits `(1, 43, vocab)`; a decodificação CTC gulosa fica fora do TFLite.

## Pontos de atenção e armadilhas conhecidas

1. **Caminhos absolutos de contêiner nos notebooks:** os notebooks de treino contêm caminhos de ambiente Docker/DGX (`/home/jovyan/work/...` ou `/home/jovyan/privado/wolosky_notebooks/...`). Ao editar ou rodar localmente, valide `PATH` / `DATASET_ROOT` sem sobrescrever acidentalmente caminhos de DGX se não solicitado.
2. **Cópias duplicadas dos módulos `YuNet_n_*.py`:** existem cópias locais em `ocr_Yunet/ocr_Yunet_v0_local/`, `ocr_Yunet/ocr_Yunet_v1_dgx/`, `teste_inferencia_torch/yunet_utils/`, `tensorflow_ocr/TF_Yunet_OCR_v1/` e `tensorflow_ocr/TF_Yunet_OCR_v2_dgx/`.
   - As cópias PyTorch em `ocr_Yunet_v0_local/` e `teste_inferencia_torch/yunet_utils/` são idênticas; `ocr_Yunet_v1_dgx/YuNet_n_detect_utils.py` usa uma versão anterior do cálculo de mAP (por isso `val_map` ficou `0.0000` em `ocr_Yunet_v1_dgx/metrics.csv`).
   - As cópias TensorFlow em `TF_Yunet_OCR_v1/` e `TF_Yunet_OCR_v2_dgx/` são idênticas.
   - Ao corrigir bugs nesses arquivos, verifique quais cópias precisam ser sincronizadas.
3. **Fallback de diretório em `teste_inferencia_torch/yunet_inference.ipynb`:** a célula 0 ainda usa `NOTEBOOK_DIR / "teste_inferencia"` como fallback quando executado fora da pasta `teste_inferencia_torch/` (enquanto `yunet_det_recog_mobilenet.ipynb` já usa `"teste_inferencia_torch"`).
4. **Política de versionamento (`.gitignore`):**
   - **Nunca** adicione ao Git os dados em `dataset-text-ocr/textocr_official_facebook/` ou `textocr_yolo_labels/` (~16 GB), logs `runs/`, `.ipynb_checkpoints/`, checkpoints redundantes (`last_ocr.pt` etc.) ou `val_detections_threshold_*.png` (~15 MB cada).
   - Mantenha versionados apenas os pesos essenciais de inferência (`teste_inferencia_torch/weights/*.pt`), o peso final do detector TF (`tensorflow_ocr/TF_Yunet_OCR_v2_dgx/best_yunet_n_detector.weights.h5`) e os modelos `.tflite`.
5. **Tamanho de notebooks:** alguns notebooks de detecção possuem 14–17 MB por causa de gráficos PNG embutidos nas saídas. Evite gerar novas saídas de alta resolução desnecessárias ao editar notebooks existentes.
6. **Dependência de avaliação mAP:** o cálculo de mAP na v0 (PyTorch) e em TensorFlow exige `faster-coco-eval` instalado (não faz fallback silencioso).
7. **Imagens CMYK no TextOCR:** `dataset-text-ocr/textocr_official_facebook/train_images/` contém **44 JPEGs em modo CMYK** (além de 238 em escala de cinza `L`). Não usar `tf.io.decode_jpeg(..., channels=3)` diretamente sem fallback — use `PIL.Image.open(...).convert("RGB")` (o `make_loader` agrupado por imagem em `TF_ocr_wolosky_textocr_facebook_v1` já resolve isso decodificando cada JPEG 1× por época em ~10.700 recortes/s).
8. **Divergência `mixed_bfloat16 → float32` na MobileNetV2 (Keras 3 / TF 2.18):** validado por `checks/check_tflite_parity.py` (`v1`) e confirmado na prática na `v1.1` — treinar a MobileNetV2 (53 camadas de `BatchNorm`) em `mixed_bfloat16` gera desvio forte nos logits ao exportar para `float32` / `TFLite FP32` (`Loss 1,45 → 5,91`), enquanto treinar em **`float32` + TF32** (`v1.1`) atingiu paridade exata (`Loss 1,3959` vs `1,3958`, `CER 33,23%` vs `33,23%`) e foi até ligeiramente mais rápido na RTX 3090 (~24,5 min/época). Para modelos destinados a **TFLite FP32/INT8**, sempre use **`float32` + TF32**.
9. **Keras 3 `dtype` e `tf.lite.Interpreter`:** no TF 2.18 / Keras 3, `KerasTensor.dtype` já é `str` (não usar `.dtype.name`); para carregar o interpretador TFLite via TensorFlow, use `import tensorflow as tf; tf.lite.Interpreter` (e não `__import__("tensorflow.lite")`).

## Próximos passos conhecidos do projeto

- Promover os novos `ocr_recognizer_{fp32,int8}.tflite` e `ocr_config.json` da `v1.1` (ou da futura `v2_dgx`) para `teste_inferencia_tflite/weights/`.
- Migrar as otimizações de pipeline da `v1.1` para `tensorflow_ocr/TF_ocr_wolosky_textocr_facebook_v2_dgx/TF_ocr_wolosky_textocr_facebook_v2_dgx.ipynb` com **`float32` + TF32** (sem `mixed_bfloat16`), **15–20 épocas** (`B=64`) ou **10 épocas** (`B=32`), `CALIBRATION_SAMPLES = 1000` e `PATH` da DGX, e executar treino + exportação TFLite FP32/INT8.
- Avaliar otimizações de modelo para reduzir latência no **ESP32-S3** (ex.: reconhecedor com `MAX_WIDTH` reduzido de `1352 → 256/320`, vocabulário de `902 → ~95` caracteres ou QAT para fechar o gap PTQ de ~6 p.p. no INT8).
- Manter `README.md` e `AGENTS.md` atualizados quando novos experimentos forem concluídos ou novos pesos forem promovidos para inferência.
