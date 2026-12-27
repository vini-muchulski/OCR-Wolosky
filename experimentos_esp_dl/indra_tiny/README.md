# Indra Tiny — referência ONNX no PC

O experimento usa os pesos originais [Indra Tiny](https://huggingface.co/datalab-to/indra-tiny) de [hf_data](hf_data/README.md). As duas etapas não alteram os ONNX nem fazem nova quantização. Segundo a [Datalab](https://www.datalab.to/blog/indra-tiny-launch), DET e REC já armazenam pesos INT8. O tipo das ativações deve ser verificado separadamente.

## Ambiente

Execute nesta pasta. Se o ambiente local já existir, pule a primeira linha.

```bash
uv venv --python 3.11 venv
source venv/bin/activate
uv pip install -r requirements.txt
set -o pipefail
```

O pacote [indra-ocr 1.3.1](https://pypi.org/project/indra-ocr/1.3.1/) recebe o diretório local diretamente. Não é necessário baixar o conjunto completo ou gerar arquivos de calibração. Os arquivos `export_esp_dl.py` e `prepare_calibration.py` ainda são cópias do experimento PP-OCRv6 e não participam destas etapas.

## 1. Inspeção

```bash
python inspect_onnx.py | tee inspect_onnx.txt
```

O [script](inspect_onnx.py) verifica os dois grafos, lista operadores, dimensões, tipos de entrada, inicializadores e operações de quantização. Os tipos das duas entradas de Conv e MatMul mostram a precisão usada no grafo após os Cast e DequantizeLinear. Para a escala, `()` indica escalar e `None` indica que a escala não está diretamente nos inicializadores.

- DET recebe `x` em escala de cinza, com formato `[1, 1, H, W]`. A inspeção usa entradas quadradas de 512 e 1024 pixels.
- REC recebe `x` de formato `[B, 1, 96, W]` e `widths` INT64 com as larguras válidas. A linha de 32 pixels ocupa o centro de uma janela de três alturas. A inspeção usa lote 1 e larguras de 320, 640 e 1024. As saídas são `ids`, `lengths` e `logits`.

Para testar apenas uma combinação, use `python inspect_onnx.py --det 512 --rec 320`.

A inspeção acrescenta operações Shape em uma cópia em memória e executa entradas sintéticas na CPU. Para cada nó, contabiliza as saídas antes de liberar as entradas após o último uso. Mantém as saídas finais e exclui os tensores constantes. A coluna ONNX considera os tipos originais. A16 e A8 simulam apenas o tamanho das ativações flutuantes com dois ou um byte por elemento, mantendo índices e máscaras nos tipos originais.

A soma dos picos representa duas arenas independentes. Não mede o uso real de PSRAM. Fusões, operações in-place, pesos descompactados, alinhamento, buffers temporários, imagem e rede podem mudar o resultado. O ESP32-S3 tem 8 MiB de PSRAM para o sistema inteiro. A compatibilidade dos operadores com ESP-DL ainda precisa ser validada.

## 2. Qualidade de DET + REC

```bash
python evaluate_detection.py | tee ocr_1024.txt
python evaluate_detection.py --size 512 | tee ocr_512.txt
```

O [avaliador](evaluate_detection.py) chama [OrtOCR.detect e OrtOCR.recognize](https://github.com/datalab-to/indra/blob/main/indra_ocr/pipeline.py) nas [oito imagens da v5](../../firmware/esp32-s3-code-v5_ppocrv6/python/imgs/), sem correção de rotação, layout ou tabelas. Usa CPU, uma thread, lote 1 e desativa a segunda passagem adaptativa do detector. O padrão de 1024 vem de `meta.json`. O lado menor é proporcional com preenchimento até múltiplo de 32. O REC usa recortes da imagem original com largura dinâmica nas duas execuções. Alterar o lado do DET não reproduz a limitação do buffer da v6.

Cada pasta `results_ocr_<lado>/` recebe oito PNGs com caixas e transcrições, além de `results.csv` com tempos em ms, textos e métricas por imagem. O número ao lado da linha é a confiança do reconhecimento. Os tempos incluem o processamento auxiliar de cada etapa, sem carga, leitura de disco ou geração dos gráficos. São medições no PC, sem aquecimento dedicado.

Transcrevi as [referências](references.tsv) a partir das imagens. As estrelas da UFSC contam como quatro símbolos, o cursor do e-mail foi excluído e os hífens de fim de linha do livro foram preservados. A avaliação lê de cima para baixo e da esquerda para a direita na mesma linha. Normaliza Unicode NFC e espaços, preservando caixa, acentos e pontuação. CER e WER globais dividem a soma das distâncias de edição pela quantidade total de caracteres ou palavras da referência. Erros de detecção e ordem também entram na conta. O conjunto não possui caixas anotadas para medir mAP.

## 2.1. Reconhecimento isolado no TextOCR

```bash
python evaluate_recognition.py | tee textocr.txt
```

O [teste isolado](evaluate_recognition.py) requer o TextOCR oficial em `../../dataset-text-ocr/textocr_official_facebook/`. Usa a seleção da [avaliação anterior](../PP-OCRv6_tiny_rec_onnx/evaluate_recognition.py) com seed 42, vocabulário comum da v4 e PP-OCRv6, limite de 24 passos CTC e 1.000 anotações de validação. Mantém a amostra sem filtrar pelo vocabulário do Indra.

O REC recebe cada recorte de palavra isolado, sem acesso ao restante da página. Leituras vazias entram como erros. O teste registra CER e acerto exato sem normalização e salva as previsões em `results_textocr/results.csv`. Compare com as [métricas de reconhecimento anteriores](../PP-OCRv6_tiny_rec_onnx/README.md). Esse teste de palavras não mede a capacidade de reconhecer linhas longas.
