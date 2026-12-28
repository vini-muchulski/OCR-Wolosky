# Indra Tiny — avaliação e preparação ONNX para ESP32-S3

O experimento usa os pesos originais [Indra Tiny](https://huggingface.co/datalab-to/indra-tiny) de [hf_data](hf_data/README.md). Os originais permanecem intactos. Segundo a [Datalab](https://www.datalab.to/blog/indra-tiny-launch), DET e REC já armazenam pesos INT8. A inspeção local mostrou que as convoluções de ambos e os MatMul do REC recebem tensores FLOAT após a desquantização.

## Ambiente

Execute nesta pasta. Se o ambiente local já existir, pule a primeira linha.

```bash
uv venv --python 3.11 venv
source venv/bin/activate
uv pip install -r requirements.txt
mkdir -p results/results_txt
set -o pipefail
```

O pacote [indra-ocr 1.3.1](https://pypi.org/project/indra-ocr/1.3.1/) recebe o diretório local diretamente. As etapas 1 a 5 dispensam dados de calibração. A etapa 6 usa o conjunto de treino do TextOCR e a etapa 7 usa o ambiente separado do ESP-PPQ.

## 1. Inspeção

```bash
python inspect_onnx.py | tee results/results_txt/inspect_onnx.txt
```

O [script](inspect_onnx.py) verifica os dois grafos, lista operadores, dimensões, tipos de entrada, inicializadores e operações de quantização. Os tipos das duas entradas de Conv e MatMul mostram a precisão usada no grafo após os Cast e DequantizeLinear. Para a escala, `()` indica escalar e `None` indica que a escala não está diretamente nos inicializadores.

- DET recebe `x` em escala de cinza, com formato `[1, 1, H, W]`. A inspeção usa entradas quadradas de 512 e 1024 pixels.
- REC recebe `x` de formato `[B, 1, 96, W]` e `widths` INT64 com as larguras válidas. A linha de 32 pixels ocupa o centro de uma janela de três alturas. A inspeção usa lote 1 e larguras de 320, 640 e 1024. As saídas são `ids`, `lengths` e `logits`.

Para testar apenas uma combinação, use `python inspect_onnx.py --det 512 --rec 320`.

A inspeção acrescenta operações Shape em uma cópia em memória e executa entradas sintéticas na CPU. Para cada nó, contabiliza as saídas antes de liberar as entradas após o último uso. Mantém as saídas finais e exclui os tensores constantes. A coluna ONNX considera os tipos originais. A16 e A8 simulam apenas o tamanho das ativações flutuantes com dois ou um byte por elemento, mantendo índices e máscaras nos tipos originais.

A soma dos picos representa duas arenas independentes. Não mede o uso real de PSRAM. Fusões, operações in-place, pesos descompactados, alinhamento, buffers temporários, imagem e rede podem mudar o resultado. O ESP32-S3 tem 8 MiB de PSRAM para o sistema inteiro. As arenas medidas na v7 foram de 4.980.736 B para o DET e 1.556.800 B para o REC, além dos parâmetros e demais alocações.

## 2. Qualidade de DET + REC

```bash
python evaluate_detection.py | tee results/results_txt/ocr_1024.txt
python evaluate_detection.py --size 512 | tee results/results_txt/ocr_512.txt
```

O [avaliador](evaluate_detection.py) chama [OrtOCR.detect e OrtOCR.recognize](https://github.com/datalab-to/indra/blob/main/indra_ocr/pipeline.py) nas [oito imagens da v5](../../firmware/esp32-s3-code-v5_ppocrv6/python/imgs/), sem correção de rotação, layout ou tabelas. Usa CPU, uma thread, lote 1 e desativa a segunda passagem adaptativa do detector. O padrão de 1024 vem de `meta.json`. O lado menor é proporcional com preenchimento até múltiplo de 32. O REC usa recortes da imagem original com largura dinâmica nas duas execuções. Alterar o lado do DET não reproduz a limitação do buffer da v6.

Cada pasta `results_ocr_<lado>/` recebe oito PNGs com caixas e transcrições, além de `results.csv` com tempos em ms, textos e métricas por imagem. O número ao lado da linha é a confiança do reconhecimento. Os tempos incluem o processamento auxiliar de cada etapa, sem carga, leitura de disco ou geração dos gráficos. São medições no PC, sem aquecimento dedicado.

As [referências](results/results_txt/references.tsv) foram transcritas a partir das imagens. As estrelas da UFSC contam como quatro símbolos, o cursor do e-mail foi excluído e os hífens de fim de linha do livro foram preservados. A avaliação lê de cima para baixo e da esquerda para a direita na mesma linha. Normaliza Unicode NFC e espaços, preservando caixa, acentos e pontuação. CER e WER globais dividem a soma das distâncias de edição pela quantidade total de caracteres ou palavras da referência. Erros de detecção e ordem também entram na conta. O conjunto não possui caixas anotadas para medir mAP.

## 2.1. Reconhecimento isolado no TextOCR

```bash
python evaluate_recognition.py | tee results/results_txt/textocr.txt
```

O [teste isolado](evaluate_recognition.py) requer o TextOCR oficial em `../../dataset-text-ocr/textocr_official_facebook/`. Usa a seleção da [avaliação anterior](../PP-OCRv6_tiny_rec_onnx/evaluate_recognition.py) com seed 42, vocabulário comum da v4 e PP-OCRv6, limite de 24 passos CTC e 1.000 anotações de validação. Mantém a amostra sem filtrar pelo vocabulário do Indra.

O REC recebe cada recorte de palavra isolado, sem acesso ao restante da página. Leituras vazias entram como erros. O teste registra CER e acerto exato sem normalização e salva as previsões em `results_textocr/results.csv`. Compare com as [métricas de reconhecimento anteriores](../PP-OCRv6_tiny_rec_onnx/README.md). Esse teste de palavras não mede a capacidade de reconhecer linhas longas.

## 3. Simulação das entradas do ESP32-S3

```bash
python -u evaluate_detection.py --simulate-esp32 | tee results/results_txt/simulation_512.txt
```

O DET e o REC usam o mesmo buffer de 512×512 em escala de cinza (256 KiB), com proporção preservada e margens brancas centralizadas. O lote é 1. O controle usa REC dinâmico. Compare-o com a execução anterior de `--size 512` (CER 1,00%, WER 3,88%, seis imagens exatas) para medir o efeito combinado da nova geometria do DET e dos recortes na resolução reduzida.

Compare então o controle com REC 96×320, 96×640 e 96×1024. Linhas largas são comprimidas horizontalmente sem truncar o texto. Linhas estreitas recebem zeros à direita após normalização. A entrada `widths` informa a largura útil e `lengths` limita a decodificação CTC. O filtro de confiança de 0,5 é mantido. Não há divisão de linhas.

`results_esp32_512/summary.csv` reúne as métricas. Cada subpasta contém as imagens anotadas e o CSV individual. As quatro execuções devem detectar as mesmas regiões. Verifique especialmente os dois parágrafos de livro antes de escolher a menor largura que preserva a leitura.

Os tamanhos são impostos nas entradas do ONNX Runtime. Os grafos originais continuam dinâmicos. Esta etapa não mede latência ou memória na placa e ainda não verifica a conversão para ESP-DL.

## 4. Preparar e validar os grafos estáticos

Na simulação, as quatro configurações detectaram 38 regiões. O REC de largura 640 obteve CER de 1,33% e WER de 6,31%, com cinco das oito imagens exatas. Apenas `image_livro_3.png` mudou em relação ao REC dinâmico. A largura 320 atingiu CER de 18,87% e a de 1024 igualou os 1,08% do controle dinâmico.

```bash
set -o pipefail
python -u export_esp_dl.py 2>&1 | tee results/results_txt/prepare_onnx.txt
```

O [exportador](export_esp_dl.py) mantém o opset 21 e materializa as saídas constantes de Cast e DequantizeLinear com ONNX Runtime. Isso preserva a precisão disponível nos pesos distribuídos. Não recupera o checkpoint anterior à quantização. O script elimina ramos sem uso e funde em Gelu apenas as sequências reconhecidas com as constantes esperadas.

| Arquivo | Entradas | Saídas |
|---|---|---|
| `build/detector_512.onnx` | `x` FLOAT [1,1,512,512] | `out` FLOAT [1,3,256,256] |
| `build/recognizer_640.onnx` | `x` FLOAT [1,1,96,640], `widths` INT64 [1] | `lengths` INT64 [1], `logits` FLOAT [1,160,1698] |

O REC mantém a largura útil variável para a máscara, mesmo com o formato de entrada fixo. O Gather final permanece no grafo para preservar a ordem das classes. ArgMax e CTC ficam no PC nesta etapa.

A inspeção recalcula os picos de ativações e compara os operadores com o arquivo gerado `dl_module_register.inc` da v6, se disponível. Um nome ausente indica necessidade de revisão ou conversão. Um nome presente não garante suporte à combinação de atributos, formato e precisão.

A [validação](validate_onnx.py) compara mapas, caixas e logits com tolerâncias absoluta e relativa de 1e-4. Exige igualdade das sequências de IDs válidos, dos comprimentos e das transcrições nas oito imagens. Apenas depois da validação os dois arquivos substituem as versões anteriores em `build/`. Para conferir novamente arquivos já gerados, execute `python validate_onnx.py`.

Este procedimento ainda não calibra, não gera arquivos `.espdl` e não altera o firmware.

## 5. Adaptar os operadores para ESP-DL

Os [grafos estáticos de referência](results/results_txt/prepare_onnx.txt) preservaram as 38 regiões, CER de 1,33% e WER de 6,31%. Com os dois arquivos da etapa 4 em `build/`, execute:

```bash
set -o pipefail
python -u prepare_espdl.py 2>&1 | tee results/results_txt/prepare_espdl.txt
```

O [script](prepare_espdl.py) mantém os arquivos anteriores e só publica os novos ONNX após a validação.

| Arquivo em `build/` | Entradas FLOAT | Saída FLOAT |
|---|---|---|
| `detector_512_espdl_ready.onnx` | `x` [1,1,512,512] | `raw` [1,3,256,256] |
| `recognizer_640_espdl_ready.onnx` | `x` [1,1,96,640], `mask` [1,1,160] | `logits` [1,160,1698] |

- DET termina em DepthToSpace. Antes de decodificar as caixas, mantenha o canal 0 e aplique `8 × softplus(x)` aos canais 1 e 2. A forma estável é `8 × (max(x, 0) + log1p(exp(-abs(x))))`.
- REC usa `n = (largura_útil + 3) // 4`, com largura entre 1 e 640 antes do preenchimento à direita. Os primeiros `n` valores da máscara são 1 e os demais são 0. O CTC usa apenas os primeiros `n` passos. A largura útil varia entre recortes, inclusive na calibração futura.
- A normalização em modo de inferência é substituída por Mul e Add com constantes por canal calculadas a partir dos parâmetros originais e de epsilon.

O teste compara a transformação externa do DET com o trecho removido e verifica comprimentos e máscaras para todas as 640 larguras. Em seguida, recalcula os picos teóricos e aplica a validação da etapa 4 contra os modelos de `hf_data/`. Para repetir somente a paridade nas imagens, use `python validate_onnx.py --espdl-ready`.

Confira a mensagem `Sem registro direto na v6` dos dois modelos. A comparação por nome ainda não valida os kernels quantizados, as duas entradas do REC ou a alocação na placa. Os arquivos permanecem em FP32 e ainda precisam passar pelo ESP-PPQ.

## 6. Preparar a calibração

Na pasta do Indra, use o ambiente que executou a validação ONNX. É necessário ter `TextOCR_0.1_train.json` e `train_images/` em `../../dataset-text-ocr/textocr_official_facebook/`.

```bash
source venv/bin/activate
set -o pipefail
mkdir -p results/results_txt
python -u prepare_calibration.py 2>&1 | tee results/results_txt/calibration.txt
```

O [preparo](prepare_calibration.py) embaralha os nomes de treino sem reposição com seed 42. As imagens passam pela mesma conversão para grayscale e pelo mesmo letterbox branco da simulação. As oito imagens de avaliação ficam fora da seleção.

| Arquivo local | Entradas FP32 | Seleção |
|---|---|---|
| `calibration/det.npz` | `x` [256,1,512,512] | Primeiras 256 imagens, inclusive as que não produzem linhas |
| `calibration/rec.npz` | `x` [256,1,96,640], `mask` [256,1,160] | Uma linha por imagem até obter 256 recortes |

O DET original seleciona as regiões de treino do REC. São aceitas caixas de pelo menos quatro pixels de altura e largura igual ou superior à altura. A seleção prioriza a faixa de largura útil menos representada entre as disponíveis na imagem, com desempate aleatório. Examine a distribuição impressa por faixa. O treino do TextOCR pode conter poucas linhas compridas de documentos impressos.

Os arquivos guardam os nomes de origem e, para o REC, as caixas no canvas e as larguras antes do preenchimento. Reutilize os mesmos arquivos para comparar variantes. A pasta `calibration/` fica fora do Git.

## 7. Quantizar e exportar para ESP32-S3

O ESP-PPQ 1.3.18 exige ONNX abaixo de 1.20. O ambiente da preparação usa ONNX 1.24.0. Para manter os dois separados, invoque o Python do [experimento PP-OCRv6 DET](../PP-OCRv6_tiny_det_onnx/README.md#reprodução) com ESP-PPQ instalado. Apenas o interpretador e as dependências vêm desse ambiente. Modelos e dados são os do Indra.

```bash
PPQ_PYTHON=../PP-OCRv6_tiny_det_onnx/venv/bin/python
set -o pipefail
"$PPQ_PYTHON" -u quantize_espdl.py --model det --variant W16A16 2>&1 | tee results/results_txt/det_w16a16.txt
```

O [exportador](quantize_espdl.py) verifica quantidade, formatos, intervalo de valores e máscaras antes da quantização. Usa um recorte ou imagem real na inferência inicial, lote 1, CPU e alvo `esp32s3`. O ESP-PPQ simplifica uma cópia temporária do ONNX. O script verifica a presença dos três arquivos de saída antes de publicá-los em `build/`.

- `detector_512_esp32s3_w16a16.espdl` contém o modelo para a placa.
- `detector_512_esp32s3_w16a16.info` descreve o grafo e os tensores.
- `detector_512_esp32s3_w16a16.json` contém a configuração de quantização.

Depois de conferir o relatório do DET, use o mesmo terminal para a tentativa separada do REC com as entradas `x` e `mask`.

```bash
"$PPQ_PYTHON" -u quantize_espdl.py --model rec --variant W16A16 2>&1 | tee results/results_txt/rec_w16a16.txt
```

As variantes aceitas são W8A8, W8A16 e W16A16. O nome de saída inclui modelo, alvo e variante. Repetir a mesma combinação substitui seus arquivos e o log. O relatório de erro do ESP-PPQ mede diferenças numéricas. O DET W8A8 produziu zero regiões nas oito imagens locais. A v7 utiliza W16A16 nos dois modelos.

## 8. Qualidade após quantização e execução na v7

A preparação decompõe as 16 convoluções de 14 grupos do REC em 16 Split, 224 convoluções comuns e 16 Concat. A exportação ajusta o eixo do Gather final de −1 para 2 para preservar as 1.698 classes. Se o REC foi gerado antes dessas alterações, repita as etapas 5 e 7.

No ambiente Indra com Python 3.11, execute a comparação com o ESP-PPQ do ambiente separado.

```bash
PPQ_LIB=../PP-OCRv6_tiny_det_onnx/venv/lib/python3.11/site-packages
PYTHONPATH="$PPQ_LIB" venv/bin/python -u evaluate_quantization.py --w16-only 2>&1 | tee results/results_txt/evaluate_split.txt
```

| DET | REC | Regiões | Pares | IoU médio | CER | WER |
|---|---|---:|---:|---:|---:|---:|
| FP32 | FP32 | 38 | 38 | 1,000 | 1,33% | 6,31% |
| FP32 | W16A16 | 38 | 38 | 1,000 | 1,25% | 6,31% |
| W16A16 | FP32 | 39 | 38 | 0,986 | 1,25% | 5,83% |
| W16A16 | W16A16 | 39 | 38 | 0,986 | 1,16% | 5,83% |

Na [simulação no PC](results/results_txt/evaluate_split.txt), os pares usam as caixas FP32 como referência com IoU ≥ 0,5. O IoU mede a concordância entre detectores. CER e WER usam as transcrições manuais.

Na [v7 por HTTP](../../firmware/esp32-s3-code-v7_indra_ocr/README.md#resultados-na-placa), o ESP32-S3 processou 39 regiões nas mesmas oito imagens, com CER de 1,08% e WER de 5,34%. A execução depende das correções locais de Resize INT16 e da máscara do REC. Há diferenças numéricas entre a placa e o simulador. A amostra é insuficiente para concluir superioridade de uma configuração.
