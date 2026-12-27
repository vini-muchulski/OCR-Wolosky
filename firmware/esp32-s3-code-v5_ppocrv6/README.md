# ESP32-S3 v5 — YuNet-N INT8 + PP-OCRv6 Tiny Rec W16A16

O ESP32-S3 N16R8 recebe uma imagem RGB por HTTP, detecta palavras com YuNet-N (TFLite Micro e ESP-NN dual-core) e reconhece cada recorte com PP-OCRv6 (ESP-DL 3.3.18). O [cliente Python](python/teste_inferencia.py) ordena as palavras por linha e grava as imagens anotadas em `python/results/`.

**Configuração atual.** Letterbox branco, confiança mínima de 0,25, NMS com IoU de 0,35 e ESP-DL em `MULTI_CORE`. O firmware está em teste com margens adaptativas. A [referência sem margens](python/results_letterbox_nms035/results.txt) usa os mesmos limiares.

## Gravação

A [v6](../esp32-s3-code-v6_ppocrv6/README.md) também usa `src/recognizer.cpp`, `data/recognizer.espdl` e `data/ctc.bin` desta pasta. Para preparar a v6, basta gerar esses arquivos e manter a estrutura de diretórios. A v6 tem configuração de Wi-Fi própria e dispensa a gravação da v5.

Em um clone novo, siga a seção [Prepare the checkout](../docs/QUICKSTART.md#prepare-the-checkout) para inicializar os submódulos e aplicar os patches da v4. Configure a rede da v5 em [src/main.cpp](src/main.cpp). O assembler incorpora `data/yunet_n_detector_int8.tflite`, `data/recognizer.espdl` e `data/ctc.bin` na aplicação. A v5 dispensa `uploadfs`.

Se os arquivos do reconhecedor estiverem ausentes, conclua a [calibração e exportação W16A16](../../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/README.md#reprodução). Em seguida, a partir da raiz do repositório, prepare os arquivos da placa.

```bash
cd firmware/esp32-s3-code-v5_ppocrv6
../../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/venv/bin/python python/prepare_test.py
```

Com os arquivos disponíveis, execute na pasta da v5. Repita a limpeza do build ao trocar os modelos.

```bash
pio run -e esp32s3 -t clean
pio run -e esp32s3 -t upload
pio device monitor -b 115200
```

Se o CMake indicar `No module named 'yaml'`, instale PyYAML no Python do ESP-IDF indicado pelo log. Neste ambiente o comando é `uv pip install --python ~/.platformio/penv/.espidf-5.5.0/bin/python PyYAML`.

## Teste por Wi-Fi

Em outro terminal na pasta da v5, substitua o IP pelo endereço exibido na serial após a conexão. Aguarde a mensagem de início do servidor.

```bash
export ESP32_IP=192.168.10.7
export OUTPUT_IMAGE_DIR="python/results_adaptive_margin_$(date +%Y%m%d_%H%M%S)"
curl "http://$ESP32_IP/status"
mkdir -p "$OUTPUT_IMAGE_DIR"
uv run --with numpy --with requests --with opencv-python --with matplotlib python/teste_inferencia.py | tee "$OUTPUT_IMAGE_DIR/results.txt"
```

- `GET /status` informa inicialização, dimensões dos tensores, memória e estado dual-core do detector.
- `POST /predict_bin` recebe exatamente 1.228.800 bytes RGB uint8 (640×640×3), sem cabeçalho de imagem. Retorna JSON com tempos, hashes, memória e `detections[]` contendo `x1`, `y1`, `x2`, `y2`, `score` do detector e `text`. As coordenadas estão na escala de 640×640.

O cliente aplica **letterbox** antes do envio. Redimensiona o maior lado para 640 px com interpolação bilinear, preserva a proporção e centraliza a imagem sobre fundo branco. Ao desenhar as caixas, desconta as margens e usa as dimensões efetivas do conteúdo. A placa recorta as palavras da imagem recebida. A variável `OUTPUT_IMAGE_DIR` separa o teste dos resultados anteriores em `python/results/`.

## Execução na placa

Os modelos são inicializados no boot e reutilizados em requisições sequenciais. O detector usa uma arena de 3.506.176 bytes e pesos em PSRAM. O ESP-DL mantém os pesos do reconhecedor na flash. Os campos de arena do reconhecedor informam o tamanho alocado pelo ESP-DL para os tensores variáveis.

Para cada caixa, a placa redimensiona o recorte para altura 48 e largura proporcional limitada a 320, converte RGB para BGR, normaliza em INT16 (expoente −14) e completa a direita com zeros. A saída de 40 passos e 6.906 classes passa por CTC guloso. `recognizer_inference_us` inclui o preparo e a decodificação de todas as palavras.

## Resultados no ESP32-S3 N16R8

Placa a 240 MHz, ESP-IDF 5.5.0, flash QIO de 16 MB e PSRAM octal de 8 MiB a 80 MHz. No teste isolado, a placa e o ESP-PPQ transcreveram `tudo` com entrada preparada no PC. A carga levou 93,9 ms, a inferência 903,4 ms e o CTC 17,3 ms.

| Memória na integração HTTP | Bytes |
|---|---:|
| Modelo YuNet-N INT8 | 169.896 |
| Modelo PP-OCRv6 W16A16 | 2.380.544 |
| Arena do detector usada / reservada | 3.339.612 / 3.506.176 |
| Tensores variáveis do ESP-DL | 558.880 |
| PSRAM livre após inicialização | 2.622.860 |
| PSRAM livre ao fim de cada requisição com letterbox | 2.530.560 |
| SRAM interna livre nas oito respostas com letterbox | 158.703 a 158.771 |

### Modos de execução do ESP-DL

O primeiro teste usou redimensionamento direto para 640×640. Os tempos abaixo cobrem apenas a etapa de reconhecimento nas três imagens comuns aos três modos. A média por recorte divide o tempo acumulado pelas 87 detecções.

| Modo | email (16) | enc_ufsc (11) | test (60) | Média por recorte |
|---|---:|---:|---:|---:|
| `SINGLE_CORE` | 15,063 s | 10,538 s | 56,175 s | 939,9 ms |
| `AUTO` | 13,137 s | 9,393 s | 48,713 s | 818,9 ms |
| `MULTI_CORE` | 13,057 s | 9,254 s | 48,437 s | 813,2 ms |

O [reconhecedor](src/recognizer.cpp) usa `MULTI_CORE`. Nesse teste, o tempo caiu 13,49% em relação ao modo de um núcleo, com as mesmas transcrições. Nas oito imagens com redimensionamento direto, `AUTO` e `MULTI_CORE` produziram os mesmos textos e hashes do detector. A diferença foi de 816,3 para 808,7 ms por recorte (0,93%). Houve uma rodada por modo, insuficiente para estimar a variabilidade desse ganho.

### Redimensionamento direto e letterbox

As duas rodadas usaram `MULTI_CORE`, confiança mínima de 0,25 e NMS com IoU de 0,45. Os tempos de processamento incluem detecção, preparo e reconhecimento. A recepção via Wi-Fi é medida separadamente em `receive_us`.

| Imagem | Caixas diretas → letterbox | Tempo direto → letterbox | Inspeção das transcrições com letterbox |
|---|---:|---:|---|
| `email.jpeg` | 16 → 16 | 15,79 → 15,92 s | Corrigiu `orabas.` para `brabas.` |
| `enc_ufsc.png` | 11 → 12 | 11,99 → 12,76 s | Duplicou `Bacharelado` e ainda cortou o fim de `Computação` |
| `image_livro_0.png` | 7 → 8 | 8,48 → 9,39 s | 8 de 8 palavras corretas |
| `image_livro_1.png` | 4 → 5 | 6,11 → 7,07 s | Persistiu a fragmentação de `CONCEITOS` e `ASTRONOMIA` |
| `image_livro_2.png` | 6 → 7 | 7,49 → 8,59 s | 7 de 7 palavras corretas, desconsiderando espaços extras |
| `image_livro_3.png` | 76 → 86 | 63,68 → 72,50 s | Melhorou o título, mas persistiram fragmentos e repetições no corpo |
| `image_livro_4.png` | 4 → 31 | 6,05 → 28,10 s | Recuperou as três linhas, com 28 de 31 termos exatos |
| `test.png` | 60 → 61 | 51,21 → 52,03 s | Removeu a repetição na primeira linha, mas produziu `laz azy` |
| **Total** | **184 → 226** | **170,80 → 206,36 s** | |

O reconhecimento passou de 148,80 para 184,19 s no conjunto, ou de 808,7 para 815,0 ms por recorte. O aumento do tempo total acompanha as 42 caixas adicionais. Algumas caixas contêm fragmentos ou duplicações, portanto a contagem sozinha não mede acurácia. A avaliação visual motivou manter o letterbox no cliente. Ainda falta medir CER e acerto exato de ponta a ponta nas oito imagens.

## Confiança e NMS no PC

O [comparador](python/compare_thresholds.py) executa o YuNet-N INT8 uma vez por imagem e reaproveita as saídas nas quatro configurações. A ordenação seleciona até 1.000 candidatos antes do NMS e mantém até 256 caixas, como no firmware.

| Painel | Confiança mínima | IoU do NMS | Caixas nas oito imagens |
|---|---:|---:|---:|
| Ref | 0,25 | 0,45 | 226 |
| A | 0,35 | 0,45 | 217 |
| B | 0,25 | 0,35 | 216 |
| C | 0,35 | 0,35 | 212 |

As contagens foram lidas nas grades de `python/results_thresholds/`. Quatro imagens mantiveram a mesma contagem em todos os painéis. Foram 16 caixas em `email`, 8 em `image_livro_0`, 7 em `image_livro_2` e 31 em `image_livro_4`. As outras quatro variaram da seguinte forma.

| Imagem | ESP32-S3 (Ref) | PC (Ref) | PC (A) | PC (B) | PC (C) |
|---|---:|---:|---:|---:|---:|
| `enc_ufsc.png` | 12 | 12 | 11 | 11 | 11 |
| `image_livro_1.png` | 5 | 5 | 4 | 4 | 4 |
| `image_livro_3.png` | 86 | 85 | 78 | 79 | 75 |
| `test.png` | 61 | 62 | 62 | 60 | 60 |

Os painéis A, B e C eliminaram a caixa duplicada de `Bacharelado`. O corte em `Computação` e a fragmentação de `ASTRONOMIA` persistiram. A configuração C removeu 14 caixas no PC. Essa redução pode incluir palavras válidas. O teste avaliou apenas a detecção.

**A referência soma 226 caixas nos dois ambientes, mas diverge em duas imagens.** O PC detectou uma caixa a menos em `image_livro_3.png` e uma a mais em `test.png`. Os hashes de entrada coincidiram nas oito imagens. Os hashes das saídas `cls`, `bbox` e `obj` divergiram em todas. Ainda falta comparar os valores dos tensores para medir a magnitude dessas diferenças.

### Reprodução

Na pasta da v5, sem a placa conectada, execute o comando abaixo.

```bash
uv run --python 3.11 --with ai-edge-litert==2.5.0 --with numpy --with opencv-python --with matplotlib --with requests python/compare_thresholds.py
```

O script salva grades 2×2 em `python/results_thresholds/`. Se existir `python/results_letterbox/results.txt`, ele compara a contagem de referência e os hashes de entrada e das saídas `cls`, `bbox` e `obj` com o log da placa. A última coluna do terminal informa quais campos divergiram.

## NMS e margens adaptativas no ESP32-S3

As três rodadas usaram as mesmas oito imagens, letterbox, confiança de 0,25 e PP-OCRv6 W16A16 em `MULTI_CORE`. Os tempos são acumulados, sem recepção por Wi-Fi. A última coluna divide o tempo de reconhecimento pelo número de recortes.

| Rodada e log | Caixas | Reconhecimento | Processamento total | Média por recorte |
|---|---:|---:|---:|---:|
| [NMS 0,45 sem margens](python/results_letterbox/results.txt) | 226 | 184,19 s | 206,36 s | 815,0 ms |
| [NMS 0,35 sem margens](python/results_letterbox_nms035/results.txt) | 217 | 176,90 s | 199,01 s | 815,2 ms |
| [NMS 0,35 com margens](python/results_adaptive_margin/results.txt) | 217 | 176,84 s | 198,87 s | 814,9 ms |

### 1. Validação da configuração B

Em [src/main.cpp](src/main.cpp), alteramos apenas `kDetNmsThreshold` de `0.45f` para `0.35f`. A configuração B manteve a confiança em 0,25 para preservar detecções de baixa confiança. Na placa, houve nove recortes a menos e o processamento caiu 7,35 s (3,56%).

- `enc_ufsc.png` passou de 12 para 11 caixas e eliminou a repetição de `Bacharelado`.
- `image_livro_1.png` passou de 5 para 4 caixas. A sobreposição em `CONCEITOS` diminuiu, mas o final da palavra continuou cortado e `ASTRONOMIA` permaneceu dividida.
- `image_livro_3.png` passou de 86 para 79 caixas. Foram eliminadas repetições como `de de dezembro`, com perda de alguns fragmentos.
- As outras cinco imagens mantiveram as transcrições. A diferença entre as 216 caixas do PC e as 217 da placa na configuração B ocorreu em `test.png` (60 contra 61).

### 2. Expansão dos recortes para reconhecimento

Após o NMS, `prepare_word_input()` arredonda os limites da caixa para fora e calcula as margens a partir da altura em pixels. Acrescenta até **15% da altura de cada lado** e **5% acima e abaixo**, com arredondamento para o pixel mais próximo. A expansão respeita a borda da imagem e metade da distância livre até a caixa vizinha. Uma sobreposição prévia bloqueia a expansão no lado afetado.

Apenas o recorte enviado ao PP-OCRv6 muda. A API e as imagens anotadas continuam mostrando as caixas originais do YuNet-N. Entre as duas rodadas com NMS 0,35, os hashes de entrada e das três saídas do detector coincidiram nas oito imagens. A PSRAM livre permaneceu em 2.530.560 bytes após cada requisição.

| Imagem | Sem margens | Com margens |
|---|---|---|
| `email.jpeg` | `Abração` | `Abraçãol`, possivelmente por incluir o cursor |
| `enc_ufsc.png` | `Computaçá` e `Universidade Federal` | `Computaçå` e `Universidade I Federal` |
| `image_livro_0.png`, `image_livro_1.png`, `image_livro_2.png` | Duas capas corretas e uma com fragmentação | Transcrições idênticas |
| `image_livro_3.png` | `nao`, `o Ju1i ano.` | `não`, `0 Ju1i ano.` |
| `image_livro_4.png` | `sao`, `especificame` (28/31 termos exatos) | `são`, `especificamer` (29/31 termos exatos) |
| `test.png` | `This IS`, `lazy fox The` | `This is`, `lazy fox. The` |

As margens recuperaram alguns acentos e sinais de pontuação, mas introduziram caracteres em palavras antes corretas. Uma rodada por configuração e inspeção visual são insuficientes para estabelecer ganho global de qualidade ou velocidade.

### Reprodução e próximo teste

1. Para reproduzir a referência sem margens, use `pad_x = 0` e `pad_y = 0` em `prepare_word_input()`. Mantenha `kDetNmsThreshold = 0.35f`. A rodada histórica de 226 caixas usou `0.45f` sem margens.
2. Para isolar a contribuição da margem vertical, o próximo teste proposto mantém os 5% verticais e define apenas `pad_x = 0`. Essa variante ainda não foi avaliada.
3. Após cada alteração, recompile e grave a placa. Repita o teste por Wi-Fi em um diretório novo. Alterar `OUTPUT_IMAGE_DIR` só muda o destino dos arquivos.
4. Com NMS 0,35, confira as 217 detecções e os hashes por imagem antes de comparar as transcrições. Para decidir quais margens manter, anote os textos de referência e meça CER e WER nas mesmas oito imagens.
