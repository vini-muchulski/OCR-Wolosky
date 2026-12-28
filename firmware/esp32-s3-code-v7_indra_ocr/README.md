# Indra Tiny no ESP32-S3 | v7

ESP32-S3 N16R8 a 240 MHz, flash de 16 MiB, PSRAM de 8 MiB, ESP-IDF 5.5.0 e ESP-DL 3.3.18. O firmware incorpora DET e REC W16A16 na flash e copia os parâmetros para RAM com `param_copy=true`. Com os parâmetros diretamente na flash, uma escrita durante a carga do Reshape do DET causou `Dbus write to cache rejected`.

## Resultados na placa

O servidor processou **39 regiões em oito imagens**. Seis transcrições coincidiram com as referências após normalização NFC e de espaços. O CER global foi **1,08%** e o WER **5,34%**, calculados pelas somas das edições e dos comprimentos de referência. Veja o [CSV com textos e tempos em µs](python/results_http/results.csv) e os [gráficos](python/results_http/).

| Imagem | Regiões | DET (s) | REC (s) | OCR (s) | CER | WER |
|---|---:|---:|---:|---:|---:|---:|
| email.jpeg | 4 | 2,141 | 3,287 | 5,960 | 0% | 0% |
| enc_ufsc.png | 8 | 2,145 | 6,539 | 9,535 | 5,26% | 25,00% |
| image_livro_0.png | 4 | 2,165 | 3,312 | 6,172 | 0% | 0% |
| image_livro_1.png | 2 | 2,168 | 1,646 | 4,208 | 0% | 0% |
| image_livro_2.png | 2 | 2,160 | 1,667 | 4,338 | 0% | 0% |
| image_livro_3.png | 8 | 2,164 | 6,734 | 10,769 | 2,20% | 11,59% |
| image_livro_4.png | 3 | 2,160 | 2,555 | 5,796 | 0% | 0% |
| test.png | 8 | 2,172 | 6,624 | 10,745 | 0% | 0% |

O OCR levou **7,190 s por imagem** em média, sem transferência HTTP. O DET consumiu 2,159 s e o REC 4,046 s (56,3% do total, 830 ms por região). Os demais 985 ms incluem preparo, pós-processamento, recortes e CTC. Em `enc_ufsc.png`, as quatro estrelas foram lidas como letras. Em `image_livro_3.png`, houve trocas como `Cristo` por `(risto`. O resultado descreve apenas essas oito imagens.

Com Wi-Fi ativo, havia 69.435 B livres de SRAM interna e 357.696 B de PSRAM. O maior bloco livre de PSRAM era de 241.664 B. Após cada uma das oito requisições, a placa registrou 351.412 B de PSRAM livre. Falta medir a estabilidade em séries longas.

## Reprodução rápida por HTTP

Com os dois arquivos `.espdl` W16A16 e respectivos `.info` em `build/` do [experimento Indra](../../experimentos_esp_dl/indra_tiny/README.md) e o vocabulário em `hf_data/meta.json`, execute a partir da raiz. Se a NVS não tiver a rede salva, configure `src/wifi_config.hpp` conforme a seção 7 antes de compilar. Use uma rede local confiável.

```bash
cd firmware/esp32-s3-code-v7_indra_ocr
source ~/.platformio/penv/bin/activate
python3 python/prepare_model.py http && pio run -j 2 -t upload && pio device monitor
```

Em outro terminal, a partir da raiz, use o IP exibido no monitor. A gravação normal dispensa `clean` e `uploadfs`.

```bash
cd firmware/esp32-s3-code-v7_indra_ocr
read -r -p "IP do ESP32-S3: " IP
../../experimentos_esp_dl/indra_tiny/venv/bin/python python/teste_inferencia.py "$IP"
```

## Diagnóstico e validação em `email.jpeg`

| W16A16 isolado | Arena | Tempo anterior | Problema observado em email.jpeg |
|---|---:|---:|---|
| DET | 4.980.736 B | 2.075.978 µs | 196.520 de 196.608 valores diferentes, MAE 937,885 em INT16 |
| REC antes da conversão | 1.556.800 B | 721.534 µs | 16 convoluções incompatíveis por execução, argmax divergente em 24 de 62 passos |

Após corrigir os três Resize do DET e as 38 multiplicações com máscara do REC, os testes em SINGLE_CORE e MULTI_CORE produziram as mesmas métricas contra o ESP-PPQ.

| Saída INT16 | Valores diferentes | MAE | Erro máximo |
|---|---:|---:|---:|
| DET, mapa bruto | 92.119 / 196.608 | 7,830231 | 899 |
| REC, logits da primeira linha | 6.521 / 271.680 | 0,024003 | 1 |

O DET ainda apresenta diferenças numéricas. O REC acertou os 62 argmax válidos, incluindo 38 blanks, e retornou `Coe Lira, tudo certo?`. Com ambos residentes, as médias de três inferências após aquecimento foram 2.130,953 ms para o DET e 812,927 ms para o REC da primeira linha. O OCR offline completo transcreveu as quatro linhas em 5,886 s.

## 1 e 2. Converter o REC e validar FP32

Na raiz do repositório, em Bash, use os ambientes existentes. Os comandos pressupõem os ONNX estáticos, a calibração e o DET W16A16 já exportado no [experimento Indra](../../experimentos_esp_dl/indra_tiny/). Mantenha o mesmo terminal para preservar as variáveis.

```bash
ROOT="$PWD"
INDRA="$ROOT/experimentos_esp_dl/indra_tiny"
V7="$ROOT/firmware/esp32-s3-code-v7_indra_ocr"
PY="$INDRA/venv/bin/python"
PPQ="$ROOT/experimentos_esp_dl/PP-OCRv6_tiny_det_onnx/venv"
PPQ_LIB="$PPQ/lib/python3.11/site-packages"
cd "$INDRA"
set -o pipefail
mkdir -p results/results_txt
"$PY" -u prepare_espdl.py 2>&1 | tee results/results_txt/prepare_split.txt
```

Cada convolução com 14 grupos recebe um Split de 56 canais em 14 blocos de 4. Cada bloco usa sua fatia dos pesos e do viés original. O Concat recompõe os canais. Esperam-se 224 convoluções comuns em substituição às 16 agrupadas. O script valida os dois grafos contra os originais nas oito imagens antes de substituir os ONNX preparados. Confira `Paridade OK`, 38 regiões, CER 1,33% e WER 6,31% para as referências atuais. Para repetir a validação, use `"$PY" validate_onnx.py --espdl-ready`.

## 3. Reexportar e avaliar W16A16

```bash
"$PPQ/bin/python" -u quantize_espdl.py --model rec --variant W16A16 2>&1 | tee results/results_txt/rec_split.txt
```

Esta exportação substitui os três artefatos do REC W16A16 em `build/`. O exportador verifica a ausência de `group = 14` e a dimensão do vocabulário. Confira o resultado simulado antes de embarcar.

```bash
PYTHONPATH="$PPQ_LIB" "$PY" -u evaluate_quantization.py --w16-only 2>&1 | tee results/results_txt/evaluate_split.txt
```

O relatório compara as quatro combinações FP32/W16A16. Os gráficos das combinações avaliadas são atualizados em `results/results_quantization/`.

## 4. Testar o REC isolado

```bash
cd "$V7"
source ~/.platformio/penv/bin/activate
preparar_indra() { PYTHONPATH="$PPQ_LIB" "$PY" -u python/prepare_model.py "$@"; }
embarcar_indra() { pio run -j 2 -t upload && pio device monitor; }
preparar_indra rec-w16a16 --test && embarcar_indra
```

O REC usa a primeira linha do DET FP32 em `email.jpeg`, entrada 1×1×96×640 e máscara 1×1×160. Confira a ausência de erros de operador, os 271.680 logits, as divergências de argmax nos passos válidos e o texto CTC esperado `Coe Lira, tudo certo?`. O tempo mede somente `model.run`. A primeira das quatro inferências fica fora da média.

Use Ctrl+C para sair do monitor entre testes. A primeira compilação após mudanças no CMake pode ser completa. O PlatformIO acompanha os arquivos incorporados por `src/model.S`. A preparação sem opções dos modelos isolados `det-w8a8`, `det-w8a16`, `det-w16a16` e `rec-w16a16` mede apenas a carga.

### Diagnóstico do REC

O firmware aplica explicitamente o prefixo válido da máscara binária nas multiplicações INT16 do REC, inclusive após transposição. Usa o comprimento da entrada atual, preserva os expoentes e zera o padding. A implementação pressupõe linhas alinhadas à esquerda com zeros à direita. Na primeira linha de `email.jpeg`, os 5.488 elementos de padding de `_1c8` ficaram zerados.

Após a conversão, o primeiro teste na placa ainda teve 24 divergências de argmax em 62 passos e texto vazio. Para investigar, execute no mesmo terminal:

```bash
preparar_indra rec-w16a16 --trace && embarcar_indra
```

Compare os dois modos de CPU, a contagem de blanks e a confiança antes do limiar de 0,5. Se todos os passos forem blank, o CTC não tem caracteres para emitir. As sondas comparam 512 posições de cada tensor disponível, incluindo a primeira convolução decomposta, a atenção e a entrada do Gather. Uma diferença nas sondas indica onde investigar e não prova qual operador falhou.

## 5. Diagnosticar o DET

O ESP-DL 3.3.18 instalado tem a especialização de Resize INT16 vazia em dl_base_resize.cpp. A v7 registra uma implementação local para os três aumentos 2× por vizinho mais próximo (NHWC, 24 canais, expoentes iguais). Confira a contagem de três substituições no boot. Uma referência anterior continua válida. Ao regenerar o trace, as sondas adicionais permitem comparar entradas e saídas dos três Resize.

```bash
preparar_indra det-w16a16 --trace && embarcar_indra
```

O teste compara os 196.608 valores do mapa bruto NHWC antes do Softplus em MULTI_CORE e SINGLE_CORE. MAE e máximo estão em unidades INT16. Depois executa uma passagem MULTI_CORE por tensor intermediário comum ao grafo simulado e à exportação. Cada passagem captura um tensor completo temporário e compara 512 posições. A amostragem identifica regiões do grafo a investigar e pode deixar diferenças de fora. As ramificações não formam uma sequência linear.

- Se apenas MULTI_CORE divergir, investigue o kernel paralelo.
- Se ambos divergirem, compare os primeiros blocos e as duas ramificações antes da fusão. Confira as sondas de Reshape e Transpose.
- Se `_170` estiver próximo da referência e `raw` divergir muito, investigue a transformação DepthToSpace e o layout.
- Use `--test` no lugar de `--trace` para medir somente as quatro execuções MULTI_CORE.

## 6. Medir os modelos residentes

```bash
preparar_indra resident && embarcar_indra
```

Mantém os dois modelos carregados e executa os dois testes com entradas independentes. O preparador confere o SHA-256 de cada modelo contra o registrado em `data/det.bin` e `data/rec.bin` pelos testes isolados. Se mudar os pesos, repita o teste correspondente.

## 7. OCR completo

### Offline

```bash
preparar_indra offline && embarcar_indra
```

Usa `email.jpeg` em escala de cinza com letterbox branco 512×512 na flash. O DET gera três canais. O pós-processamento aplica limiar de logit positivo, componentes de quatro vizinhos com pelo menos dois pixels e distâncias verticais por Softplus. A busca reutiliza o mapa bruto, que é consumido nessa etapa. A ordenação usa linhas e posição horizontal. Cada região recebe contexto vertical de três janelas, redimensionamento até 96×640, máscara e CTC guloso com confiança mínima de 0,5. Há um limite de 64 regiões. O redimensionamento embarcado pode arredondar pixels de forma diferente do OpenCV. A montagem dos tokens UTF-8 não aplica regras especiais de fórmulas LaTeX ou composição de jamo.

### HTTP em rede local

O maior bloco livre medido após OCR offline foi de 241.664 B. Uma imagem GRAY8 ocupa 262.144 B. Para evitar outra alocação, o servidor recebe a imagem na saída do REC (543.360 B). Após a detecção e a extração das caixas, copia os pixels para a entrada do DET (524.288 B), que permanece livre durante os recortes e o reconhecimento. Essa estratégia exige arenas separadas e uma requisição por vez. Não execute inferências concorrentes nesse modo.

Se a rede não estiver salva na NVS, copie `src/wifi_config.hpp.example` para `src/wifi_config.hpp` e preencha as credenciais localmente. O arquivo é ignorado pelo Git. O servidor não tem autenticação nem TLS.

```bash
preparar_indra http && embarcar_indra
```

Aguarde o IP no monitor. Após Ctrl+C, informe o IP da placa no mesmo terminal.

```bash
read -r -p "IP do ESP32-S3: " IP
"$PY" python/teste_inferencia.py "$IP"
```

O cliente consulta `GET /status` e envia 262.144 bytes GRAY8 por `POST /predict_bin`. As caixas são coordenadas no canvas 512×512. O cliente gera gráficos com caixas e texto, transcrições, CER, WER e tempos em `python/results_http/`. Uma resposta HTTP bem-sucedida não comprova paridade dos modelos.
