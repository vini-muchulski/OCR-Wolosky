# PP-OCRv6 Tiny Rec no ESP32-S3 com ESP-DL

O experimento avalia a substituição do reconhecedor MobileNetV2 da [v4 DGX](../../firmware/esp32-s3-code-v4_dgx/README.md) pelo [PP-OCRv6 Tiny Rec](hf_data/README.md). A avaliação usa recortes anotados do TextOCR para medir o reconhecimento isoladamente.

A v5 usa o YuNet-N para recortar palavras. A [v6](../../firmware/esp32-s3-code-v6_ppocrv6/README.md) reutiliza o mesmo reconhecedor W16A16 e o mesmo vocabulário da v5 para transcrever linhas do [PP-OCRv6 Tiny Det](../PP-OCRv6_tiny_det_onnx/README.md). A entrada de 48×320 e os 40 passos CTC limitam o comprimento das linhas.

## Resultados em 1.000 recortes do TextOCR

**W16A16 foi a variante escolhida para a [v5 no ESP32-S3](../../firmware/esp32-s3-code-v5_ppocrv6/README.md).** Na simulação, acertou 82 palavras a mais que a v4 INT8 e reduziu o CER em 5,71 pontos percentuais. O acerto exato foi igual ao do ONNX FP32 original.

| Reconhecedor | CER ↓ | Acerto exato ↑ | Palavras corretas |
|---|---:|---:|---:|
| MobileNetV2 v4 INT8, LiteRT | 30,46% | 50,50% | 505 |
| PP-OCRv6 ONNX FP32 original | 24,86% | 58,70% | 587 |
| PP-OCRv6 ONNX FP32 preparado | 24,86% | 58,70% | 587 |
| PP-OCRv6 FP32, simulação ESP-PPQ | 24,86% | 58,70% | 587 |
| PP-OCRv6 W8A8, simulação ESP-PPQ | 99,60% | 0,00% | 0 |
| PP-OCRv6 W8A16, simulação ESP-PPQ | 87,31% | 1,20% | 12 |
| **PP-OCRv6 W16A16, simulação ESP-PPQ** | **24,75%** | **58,70%** | **587** |

As três referências FP32 tiveram as mesmas métricas agregadas. A perda acentuada apareceu nas variantes com pesos de 8 bits. Aumentar apenas a precisão das ativações para 16 bits recuperou 12 palavras nesta amostra.

O primeiro relatório do ESP-PPQ registrou uma razão ruído/sinal de 86,548% na saída de `Gemm_2` com a rede quantizada e 1,348% ao quantizar apenas essa camada. Essa métrica mede erro numérico. A causa da perda de reconhecimento ainda está em investigação.

O `TorchExecutor` avaliou os grafos PPQ em memória na CPU. As caixas vieram das anotações. O CER da tabela mede o reconhecimento isolado nesse subconjunto e exclui erros de detecção do YuNet-N.

## Reprodução

A partir da raiz do repositório, crie o ambiente uma vez com Python 3.11 e PyTorch para CPU.

```bash
cd experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx
uv venv venv --python 3.11
source venv/bin/activate
uv pip install --torch-backend cpu -r requirements.txt
```

O [notebook de download](../../dataset-text-ocr/download_dataset.ipynb) prepara o TextOCR em `dataset-text-ocr/textocr_official_facebook/`. São necessários `TextOCR_0.1_train.json`, `TextOCR_0.1_val.json` e `train_images/`, que contém imagens dos dois conjuntos.

Com o ambiente ativo, gere os recortes uma vez e execute a comparação completa.

```bash
python prepare_calibration.py
python evaluate_recognition.py --export
```

Se os 256 PNGs já estiverem em `calibration/`, execute apenas o segundo comando. Ele prepara o ONNX, calibra as variantes quantizadas, exporta os modelos e avalia os grafos em memória na mesma execução.

| Comando alternativo | Efeito |
|---|---|
| `python export_esp_dl.py` | Gera apenas `build/recognizer.onnx` e `build/ctc.txt`. |
| `python export_esp_dl.py --calibration calibration` | Prepara e exporta as variantes sem avaliar o OCR. |
| `python evaluate_recognition.py` | Reutiliza o ONNX preparado e o vocabulário, recalibra e avalia sem gravar novos modelos. |

## Protocolo de comparação

- **Calibração** — [prepare_calibration.py](prepare_calibration.py) seleciona 256 palavras de treino com seed 42, exclui textos vazios, `.` e caixas inválidas e salva os recortes RGB em resolução original. O exportador usa todos os PNGs e JPEGs da pasta, em ordem de nome.
- **Validação** — [evaluate_recognition.py](evaluate_recognition.py) seleciona 1.000 palavras de `val` com seed 42. Todas devem pertencer ao vocabulário comum e caber nos 24 passos CTC da v4, incluindo os passos extras para caracteres consecutivos iguais. Cada modelo recebe o mesmo recorte com seu próprio pré-processamento.
- **Métricas** — a decodificação CTC gulosa agrupa repetições consecutivas e remove o token vazio. O CER divide a soma das distâncias de Levenshtein pelo total de caracteres de referência. O acerto exato preserva caixa, acentos e pontuação.

| Contrato | MobileNetV2 v4 | PP-OCRv6 Tiny Rec |
|---|---|---|
| Origem | `weights/ocr_recognizer_int8.tflite` e `weights/ocr_config.json` | `hf_data/inference.onnx` e `hf_data/inference.yml` |
| Entrada | RGB 48×384, NHWC | BGR 48×320, NCHW no ONNX e NHWC no ESP-DL |
| Redimensionamento | Proporcional, à esquerda, centralizado verticalmente sobre branco | Altura 48, largura proporcional limitada a 320, zeros à direita após normalização |
| Saída | 24 passos × 122 classes | 40 passos × 6.906 classes |

## Preparação do grafo

O [exportador](export_esp_dl.py) preserva o ONNX original, fixa a entrada em `[1, 3, 48, 320]`, converte o grafo para opset 20, recompõe dez ativações GELU e remove o Softmax final. A decodificação usa o argmax dos logits. O arquivo `ctc.txt` começa com uma linha vazia para o blank e termina com uma linha contendo um espaço.

Na primeira tentativa, o ESP-PPQ converteu duas BatchNorm isoladas em convoluções 2D que esperavam 160 canais e receberam apenas um. O exportador passou a aplicar a BatchNorm antes do Squeeze do eixo 2, mantendo a forma `[1, 160, 1, 40]` durante a normalização. A calibração W8A8 passou pelas duas fases com os 256 recortes após essa mudança.

## Artefatos em `build/`

O ESP-PPQ 1.3.18 usa o alvo `esp32s3`. Cada variante recebe o prefixo `recognizer_esp32s3_` seguido do sufixo abaixo. Os tamanhos e expoentes vieram dos arquivos locais `.espdl` e `.info` da nova rodada.

| Sufixo | Pesos / ativações | Tamanho em bytes | Escala de entrada | Escala de saída |
|---|---|---:|---:|---:|
| `w8a8` | INT8 / INT8 | 1.202.416 | 2⁻⁷ | 2⁻³ |
| `w8a16` | INT8 / INT16 nas operações compatíveis | 1.298.000 | 2⁻¹⁴ | 2⁻⁹ |
| `w16a16` | INT16 / INT16 | 2.380.544 | 2⁻¹⁴ | 2⁻⁸ |
| `fp32` | FP32, sem quantização | 4.468.192 | — | — |

O arquivo `recognizer_esp32s3.espdl` sem sufixo pertence à primeira exportação W8A8. Consulte o `.info` correspondente após cada nova calibração. O `.json` contém a configuração de quantização.

O [ESP-PPQ](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html) usa `quant_type="none"` para diagnóstico FP32. A versão instalada não oferece W8A32 ou INT32 integral. W8A16 requer ESP-DL 3.3.11 ou posterior para suporte completo.

## Validação no ESP32-S3

O firmware carregou o arquivo `recognizer_esp32s3_w16a16.espdl` da flash e transcreveu `tudo` no mesmo recorte de `email.jpeg` usado pelo ESP-PPQ. A integração com YuNet-N INT8 e HTTP foi testada em oito imagens. Com letterbox e `MULTI_CORE`, a etapa de reconhecimento levou 815,0 ms por recorte, incluindo preparo e CTC. A avaliação dos 1.000 recortes na placa continua em aberto.

Consulte o [guia da v5](../../firmware/esp32-s3-code-v5_ppocrv6/README.md) para preparar os arquivos do firmware, reproduzir o teste HTTP e comparar os modos de execução.
