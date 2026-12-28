# AGENTS.md

Guia técnico para agentes de código trabalhando no repositório **OCR-Wolosky**.

## Visão geral

O projeto implementa um pipeline de **OCR em dois estágios** (treinados separadamente), com implementações paralelas em **PyTorch** e **TensorFlow/Keras (+ TFLite FP32/INT8)**:

1. **Detecção de texto (`YuNet-N`):** localiza regiões de palavras (classe única `text`, caixas alinhadas aos eixos, entrada `640 × 640`, 75.622 parâmetros).
2. **Reconhecimento de palavras.** O modelo original usa MobileNetV2 RGB `48×1352`, a v4 usa MobileNetV2 RGB `48×384` e a v5 usa PP-OCRv6 BGR `48×320`. Os três usam CTC guloso.

As versões v6 e v7 detectam linhas em 512×512. A v6 usa PP-OCRv6 em RGB e a v7 usa Indra Tiny em escala de cinza.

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
| `tensorflow_ocr/local/TF_Yunet_OCR_v1/` | TensorFlow | Teste local do detector (interrompido) | Interrompido |
| `tensorflow_ocr/dgx/TF_Yunet_OCR_v2_dgx/` | TensorFlow/TFLite | Detector na DGX (`mAP@50 = 0,4428`) + `yunet_n_detector_{fp32,int8}.tflite` validados | Concluído |
| `tensorflow_ocr/local/TF_ocr_wolosky_textocr_facebook_v1/` | TensorFlow/TFLite | Treino otimizado local (épocas 1–5, `B=64`, `mixed_bfloat16`, 35,24% CER val) + `checks/check_tflite_parity.py` | Concluído |
| `tensorflow_ocr/local/TF_ocr_wolosky_textocr_facebook_v1.1/` | TensorFlow/TFLite | Continuação (+5 épocas, total 10, `float32 + TF32`, `LR=6e-4`): FP32 `33,23% CER` / `47,90% acc`, INT8 `39,39% CER` | Concluído |
| `tensorflow_ocr/local/TF_ocr_wolosky_textocr_facebook_v1.2/` | TensorFlow/TFLite | Continuação (épocas 11–15, `float32 + TF32`): FP32 `32,78% CER` / `48,43% acc`, INT8 **`38,55% CER` / `40,99% acc`** (usado no firmware original) | Concluído |
| `tensorflow_ocr/dgx/TF_ocr_wolosky_textocr_facebook_v2_dgx/` | TensorFlow/TFLite | Treino H100 encerrado por ES na ép. 12 durante warmup de 30% (`LR=2e-3`); melhor ép. 8 (`43,28% CER`) | Concluído (descartado) |
| `tensorflow_ocr/dgx/TF_ocr_wolosky_textocr_facebook_v3_dgx/` | TensorFlow/TFLite | 40 épocas H100 (`LR=1e-3`, warmup 10% + guarda ES): FP32 `29,75% CER` / `51,88% acc`; INT8 `41,91% CER` (logits `[-715,5, 0,0]`, `zp=127`) | Concluído |
| `tensorflow_ocr/dgx/TF_ocr_wolosky_textocr_facebook_v3.1_dgx_qat/` | TensorFlow/TFLite | +5 épocas QAT nativo Keras 3 + `LOGIT_L2=1e-4`: melhor FP32 (`29,61% CER` / `52,00% acc`), QAT sim `30,12% CER`, INT8 `39,01% CER` / `37,28% acc` | Concluído |
| `tensorflow_ocr/dgx/TF_ocr_wolosky_textocr_facebook_v4_dgx/` | TensorFlow/TFLite | MobileNetV2 `α=1.0` truncada em `block_12_add` (`s=16`), `48×384` (24 passos), 122 classes, `ReLU6`, `LOGIT_L2=1e-4`, `B=128` | Integrado à v4 |
| `experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/` | ONNX / ESP-PPQ | 256 recortes de calibração. W16A16 simulado atingiu CER de 24,75% e 58,70% de acerto exato em 1.000 recortes TextOCR | Exportado |
| `firmware/esp32-s3-code/` | ESP-IDF / C++ / TFLM | YuNet-N INT8 + MobileNetV2 CTC `48×1352`, TFLM `v1.4.4` e ESP-NN dual-core | Validado em hardware |
| `firmware/esp32-s3-code-v4_dgx/` | TFLM / ESP-NN | YuNet-N INT8 + MobileNetV2 v4 INT8 com configuração no LittleFS | Validado em hardware |
| `firmware/esp32-s3-code-v5_ppocrv6/` | TFLM / ESP-DL 3.3.18 | YuNet-N INT8 + PP-OCRv6 W16A16 em `MULTI_CORE`. Média de 815,0 ms por recorte com letterbox em oito imagens | Validado em hardware |
| `firmware/esp32-s3-code-v6_ppocrv6/` | ESP-DL | PP-OCRv6 DET W8A8 e REC W16A16 com divisão adaptativa | HTTP validado em oito imagens |
| `experimentos_esp_dl/indra_tiny/` | ONNX / ESP-PPQ | DET 512×512 e REC 96×640 W16A16 com máscara explícita | Exportado para a v7 |
| `firmware/esp32-s3-code-v7_indra_ocr/` | ESP-DL 3.3.18 | Indra Tiny W16A16, CER 1,08% e WER 5,34% no conjunto local | HTTP validado em oito imagens |

## Contratos de arquitetura e pré-processamento

### Firmware v7 (Indra Tiny)

- Preserve `param_copy=true`, as três substituições de Resize INT16 e as 38 multiplicações com máscara do REC. Consulte o [diagnóstico](firmware/esp32-s3-code-v7_indra_ocr/README.md).
- O POST recebe 262.144 bytes GRAY8. O servidor reutiliza a saída do REC e depois a entrada do DET para armazenar a imagem. Mantenha arenas separadas e requisições serializadas.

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

### Firmware v5 (`PP-OCRv6 W16A16`)

- O cliente Python preserva a proporção com letterbox branco em RGB 640×640. O firmware recorta nessa imagem e o cliente remapeia as caixas para a original.
- O reconhecedor recebe BGR INT16 `[1,48,320,3]`, expoente −14, com zeros à direita após normalização. A saída é INT16 `[1,40,6906]`, expoente −8.
- O [guia da v5](firmware/esp32-s3-code-v5_ppocrv6/README.md) descreve como gerar `recognizer.espdl` e `ctc.bin` antes do build. Os modelos são incorporados ao firmware.

### Reconhecedor original (`MobileNetV2 + Conv1d + CTC`)
- **Arquitetura:** backbone `MobileNetV2` (`output_stride = 32`, `alpha = 1.0`), redução por média na dimensão de altura, seguida por cabeça `Conv1d(C -> 128, k=1) -> ReLU -> Conv1d(128 -> 128, k=3, pad=1) -> ReLU -> Dropout(0.1) -> Conv1d(128 -> vocab, k=1)`.
- **Entrada:** tela RGB `48 × 1.352` (`IMG_HEIGHT = 48`, `MAX_WIDTH = 1352`), redimensionando a palavra preservando proporção e colando centralizada verticalmente à esquerda sobre fundo branco. Com `stride = 32`, produz **43 passos temporais** para CTC.
- **Filtros de dataset (TextOCR):** exclui transcrições vazias, `"."` e palavras cujo comprimento codificado excede a capacidade CTC.
- **Metadados de inferência:**
  - PyTorch: o checkpoint `.pt` armazena pesos + vocabulário (`index_to_char`), `blank_index`, dimensões e normalização (`normalize_mean`, `normalize_std`).
  - TensorFlow: salvos em `weights/best_ocr.weights.h5` + `weights/ocr_config.json`. Os arquivos TFLite (`ocr_recognizer_{fp32,int8}.tflite`) recebem NHWC `(1, 48, 1352, 3)` e retornam logits `(1, 43, vocab)`; a decodificação CTC gulosa fica fora do TFLite.

## Pontos de atenção e armadilhas conhecidas

1. **Caminhos absolutos de contêiner nos notebooks:** os notebooks de treino contêm caminhos de ambiente Docker/DGX (`/home/jovyan/work/...` ou `/home/jovyan/privado/wolosky_notebooks/...`). Ao editar ou rodar localmente, valide `PATH` / `DATASET_ROOT` sem sobrescrever acidentalmente caminhos de DGX se não solicitado.
2. **Cópias duplicadas dos módulos `YuNet_n_*.py`:** existem cópias locais em `ocr_Yunet/ocr_Yunet_v0_local/`, `ocr_Yunet/ocr_Yunet_v1_dgx/`, `teste_inferencia_torch/yunet_utils/`, `tensorflow_ocr/local/TF_Yunet_OCR_v1/` e `tensorflow_ocr/dgx/TF_Yunet_OCR_v2_dgx/`.
   - As cópias PyTorch em `ocr_Yunet_v0_local/` e `teste_inferencia_torch/yunet_utils/` são idênticas; `ocr_Yunet_v1_dgx/YuNet_n_detect_utils.py` usa uma versão anterior do cálculo de mAP (por isso `val_map` ficou `0.0000` em `ocr_Yunet_v1_dgx/metrics.csv`).
   - As cópias TensorFlow em `TF_Yunet_OCR_v1/` e `TF_Yunet_OCR_v2_dgx/` são idênticas.
   - Ao corrigir bugs nesses arquivos, verifique quais cópias precisam ser sincronizadas.
3. **Fallback de diretório em `teste_inferencia_torch/yunet_inference.ipynb`:** a célula 0 ainda usa `NOTEBOOK_DIR / "teste_inferencia"` como fallback quando executado fora da pasta `teste_inferencia_torch/` (enquanto `yunet_det_recog_mobilenet.ipynb` já usa `"teste_inferencia_torch"`).
4. **Política de versionamento (`.gitignore`):**
   - **Nunca** adicione ao Git os dados em `dataset-text-ocr/textocr_official_facebook/` ou `textocr_yolo_labels/` (~16 GB), logs `runs/`, `.ipynb_checkpoints/`, checkpoints redundantes (`last_ocr.pt` etc.) ou `val_detections_threshold_*.png` (~15 MB cada).
   - Mantenha versionados apenas os pesos essenciais de inferência (`teste_inferencia_torch/weights/*.pt`), o peso final do detector TF (`tensorflow_ocr/dgx/TF_Yunet_OCR_v2_dgx/best_yunet_n_detector.weights.h5`) e os modelos `.tflite`.
5. **Tamanho de notebooks:** alguns notebooks de detecção possuem 14–17 MB por causa de gráficos PNG embutidos nas saídas. Evite gerar novas saídas de alta resolução desnecessárias ao editar notebooks existentes.
6. **Dependência de avaliação mAP:** o cálculo de mAP na v0 (PyTorch) e em TensorFlow exige `faster-coco-eval` instalado (não faz fallback silencioso).
7. **Imagens CMYK no TextOCR:** `dataset-text-ocr/textocr_official_facebook/train_images/` contém **44 JPEGs em modo CMYK** (além de 238 em escala de cinza `L`). Não usar `tf.io.decode_jpeg(..., channels=3)` diretamente sem fallback — use `PIL.Image.open(...).convert("RGB")` (o `make_loader` agrupado por imagem em `TF_ocr_wolosky_textocr_facebook_v1` já resolve isso decodificando cada JPEG 1× por época em ~10.700 recortes/s).
8. **Divergência `mixed_bfloat16 → float32` na MobileNetV2 (Keras 3 / TF 2.18):** validado por `checks/check_tflite_parity.py` (`v1`) e confirmado na prática na `v1.1` — treinar a MobileNetV2 (53 camadas de `BatchNorm`) em `mixed_bfloat16` gera desvio forte nos logits ao exportar para `float32` / `TFLite FP32` (`Loss 1,45 → 5,91`), enquanto treinar em **`float32` + TF32** (`v1.1`) atingiu paridade exata (`Loss 1,3959` vs `1,3958`, `CER 33,23%` vs `33,23%`) e foi até ligeiramente mais rápido na RTX 3090 (~24,5 min/época). Para modelos destinados a **TFLite FP32/INT8**, sempre use **`float32` + TF32**.
9. **Keras 3 `dtype`, `tf.lite.Interpreter` e `tfmot`:** no TF 2.18 / Keras 3, `KerasTensor.dtype` já é `str` (não usar `.dtype.name`); carregue o interpretador via `import tensorflow as tf; tf.lite.Interpreter`; `tensorflow-model-optimization` (`tfmot`) **não suporta Keras 3** (usar wrappers STE nativos como em `v3.1_dgx_qat`).
10. **Avaliação TFLite na DGX (NUMA / XNNPACK):** nunca passar `num_threads=os.cpu_count()` (128–256 vCPUs) em um único `tf.lite.Interpreter` batch=1 — causa contenção NUMA severa (~116 s/batch). Use `ThreadPoolExecutor` (`8–16` workers) com um `Interpreter(num_threads=1)` por thread via `threading.local()`.
11. **Explosão de logits no PTQ INT8 (902 classes):** treinos longos sem `LOGIT_L2` com 902 classes derrubam os logits das classes raras até `-715` (`scale = 2,81`, `zp = 127`), empatando classes competitivas no teto `127` (`blank_index = 0` no `argmax`). A `v4_dgx` resolve isso na origem podando o vocabulário para ASCII + PT-BR, usando `ReLU6` na cabeça e `LOGIT_L2 = 1e-4` desde a época 1.
12. **PSRAM 8 MiB no ESP32-S3 com dual-core `esp-nn`:** `esp_nn_dual_core_scratch()` aloca `~200 KiB` estaticamente na 1ª inferência. Para evitar fragmentação entre requisições, `firmware/esp32-s3-code/src/main.cpp` pré-aloca no boot `image_buffer`, `shared_arena` (`3.506.176 B`), `model_buffer` (`3.065.536 B`) e buffers de pós-processamento (zero `malloc`/`free` durante `POST /predict_bin`), com `httpd` pinado no Core 0 e `esp_nn_worker` no Core 1.

## Próximos passos conhecidos do projeto

- Conferir os hashes da comparação de confiança e NMS da v5. A referência com letterbox produziu 226 caixas tanto no PC quanto na placa, com diferenças em `image_livro_3.png` e `test.png`. Validar as transcrições no ESP32-S3 antes de promover novos limiares.
- Atualizar a exceção no `.gitignore` de `!tensorflow_ocr/TF_Yunet_OCR_v2_dgx/best_yunet_n_detector.weights.h5` para `!tensorflow_ocr/dgx/TF_Yunet_OCR_v2_dgx/best_yunet_n_detector.weights.h5`.
- Manter `README.md`, `AGENTS.md` e `firmware/docs/` sincronizados quando novos experimentos forem concluídos ou promovidos.
