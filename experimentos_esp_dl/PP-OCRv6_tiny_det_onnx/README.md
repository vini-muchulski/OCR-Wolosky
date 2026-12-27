# PP-OCRv6 Tiny Det W8A8 para ESP32-S3

O [modelo ONNX original](hf_data/README.md) produz um mapa de probabilidade de texto. O [firmware v6](../../firmware/esp32-s3-code-v6_ppocrv6/README.md) usa a versão **512×512 W8A8**, extrai regiões orientadas e envia cada recorte ao [reconhecedor W16A16](../PP-OCRv6_tiny_rec_onnx/README.md). Os testes deste diretório avaliam a detecção no PC.

## Reprodução

A partir da raiz do repositório, crie o ambiente com Python 3.11 e PyTorch para CPU.

```bash
cd experimentos_esp_dl/PP-OCRv6_tiny_det_onnx
uv venv venv --python 3.11
source venv/bin/activate
uv pip install --torch-backend cpu -r requirements.txt
```

O [notebook de download](../../dataset-text-ocr/download_dataset.ipynb) prepara `TextOCR_0.1_train.json` e `train_images/` em `dataset-text-ocr/textocr_official_facebook/`. Com esses dados disponíveis, execute na pasta do detector.

```bash
python prepare_calibration.py
python export_esp_dl.py --size 512 --calibration calibration --variant W8A8
python evaluate_detection.py
```

- [prepare_calibration.py](prepare_calibration.py) sorteia 256 imagens completas de treino sem reposição, com seed 42. Salva PNGs RGB em resolução original em `calibration/full_images/`. O exportador ignora eventuais recortes antigos na raiz de `calibration/`.
- [export_esp_dl.py](export_esp_dl.py) prepara o ONNX, verifica a paridade e exporta para o alvo `esp32s3`. Sem `--variant`, tenta todas as variantes. Para verificar apenas o ONNX, use `python export_esp_dl.py --size 512`.
- [evaluate_detection.py](evaluate_detection.py) usa o ONNX de 512 e recalibra W8A8 em memória com `TorchExecutor`. A simulação não executa o binário da placa. A referência YuNet-N usa LiteRT e os parâmetros da v5.

## Preparação e memória

O exportador fixa a entrada NCHW, converte para opset 20, substitui 13 sequências com `Erf` por `Gelu` antes da simplificação e preserva a Sigmoid final. O pré-processamento aplica letterbox branco centralizado e normalização BGR conforme [inference.yml](hf_data/inference.yml).

Em 512×512, o ONNX original e o preparado apresentaram erro absoluto médio de 3,077 × 10⁻⁸ e máximo de 9,328 × 10⁻⁶ nas oito imagens da v5. O limite de erro máximo para gravar o modelo é 10⁻⁴.

| Resolução | Pico teórico INT8 | Pico teórico INT16 |
|---|---:|---:|
| 512×512 | 4,00 MiB | 8,00 MiB |
| 576×576 | 5,06 MiB | 10,13 MiB |
| 640×640 | 6,25 MiB | 12,50 MiB |

O cálculo considera as ativações simultaneamente necessárias no grafo ONNX. Na placa, o ESP-DL alocou **6.529.056 bytes (6,23 MiB)** para a arena em 512×512 W8A8. Use essa medição ao planejar a integração. As demais resoluções da tabela só tiveram estimativas no PC.

## Arquivos gerados em `build/`

| Arquivo | Uso |
|---|---|
| `detector_512.onnx` | Referência FP32 preparada, com saída 1×1×512×512 |
| `detector_512_esp32s3_w8a8.espdl` | Modelo de 579.552 bytes incorporado à v6 |
| `detector_512_esp32s3_w8a8.info` | Operadores, tensores e expoentes |
| `detector_512_esp32s3_w8a8.json` | Configurações de quantização |

A entrada do ESP-DL é INT8 NHWC `[1,512,512,3]`, expoente −6. O mapa final é INT8 `[1,512,512,1]`, expoente −7. O limiar de probabilidade > 0,2 corresponde a código ≥ 26.

## Comparação no PC

O YuNet-N INT8 recebe RGB 640×640, com confiança mínima de 0,25 e NMS IoU de 0,35. As variantes PP-OCRv6 usam 512×512 e DBPostProcess com limiar 0,2, score mínimo 0,4, expansão 1,4 e até 3.000 candidatos. O MAE compara os mapas FP32 e W8A8. A saturação mede a fração de valores de entrada que precisaram de recorte para caber em INT8, excluindo o preenchimento do letterbox.

| Painel | YuNet-N | FP32 | W8A8 | MAE | Saturação do conteúdo |
|---|---:|---:|---:|---:|---:|
| [email](results_detection_512/email.png) | 16 | 4 | 4 | 0,00286 | 97,91% |
| [enc_ufsc](results_detection_512/enc_ufsc.png) | 11 | 7 | 7 | 0,00667 | 94,14% |
| [livro 0](results_detection_512/image_livro_0.png) | 8 | 4 | 4 | 0,00877 | 1,72% |
| [livro 1](results_detection_512/image_livro_1.png) | 4 | 2 | 2 | 0,01133 | 93,21% |
| [livro 2](results_detection_512/image_livro_2.png) | 7 | 2 | 2 | 0,00711 | 8,70% |
| [livro 3](results_detection_512/image_livro_3.png) | 79 | 8 | 8 | 0,00685 | 91,78% |
| [livro 4](results_detection_512/image_livro_4.png) | 31 | 3 | 3 | 0,00342 | 85,91% |
| [test](results_detection_512/test.png) | 60 | 8 | 8 | 0,01387 | 91,61% |
| **Total de regiões** | **216** | **38** | **38** | | |

O [CSV](results_detection_512/results.csv) também registra o erro máximo e a saturação com preenchimento. FP32 e W8A8 produziram a mesma contagem por imagem, mas há diferenças locais nos mapas e nas caixas. Em `enc_ufsc.png`, ambos incluíram as estrelas como texto. O YuNet-N separa palavras e o PP-OCRv6 agrupa linhas, portanto as contagens não medem precisão ou recall.

## Validação na placa

Em `email.jpeg`, os 262.144 valores INT8 do detector coincidiram com a referência ESP-PPQ em quatro ciclos. A máscara teve 7.113 pixels ativos e a placa extraiu quatro regiões. Consulte o [guia da v6](../../firmware/esp32-s3-code-v6_ppocrv6/README.md) para reproduzir a integração, conferir a transcrição e comparar a latência com a v5.
