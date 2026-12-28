# Indra Tiny no ESP32-S3 | v7

ESP32-S3 N16R8, ESP-IDF 5.5.0, ESP-DL 3.3.18. Os modelos ficam na flash com `param_copy=true`. O operador Reshape tenta modificar dimensões durante a carga do DET. Com parâmetros diretamente na flash, a escrita causou `Dbus write to cache rejected`.

## Ponto de partida

| W16A16 isolado | Arena | Tempo anterior | Problema observado em email.jpeg |
|---|---:|---:|---|
| DET | 4.980.736 B | 2.075.978 µs | 196.520 de 196.608 valores diferentes, MAE 937,885 em INT16 |
| REC antes da conversão | 1.556.800 B | 721.534 µs | 16 convoluções incompatíveis por execução, argmax divergente em 24 de 62 passos |

A latência anterior do REC inclui falhas de execução. É preciso medir novamente. Os modos integrados são experimentais até que se verifiquem a paridade, a memória e o texto na placa.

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

## 5. Diagnosticar o DET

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

Mantém os dois modelos carregados e executa os dois testes com entradas independentes. O preparador confere o SHA-256 de cada modelo contra o registrado em `data/det.bin` e `data/rec.bin` pelos testes isolados. Se mudar os pesos, repita o teste correspondente. Confira o menor saldo de PSRAM e o maior bloco contínuo antes de reservar mais 262.144 B para HTTP.

## 7. OCR completo

### Offline

```bash
preparar_indra offline && embarcar_indra
```

Usa `email.jpeg` em escala de cinza com letterbox branco 512×512 na flash. O DET gera três canais. O pós-processamento aplica limiar de logit positivo, componentes de quatro vizinhos com pelo menos dois pixels e distâncias verticais por Softplus. A busca reutiliza o mapa bruto, que é consumido nessa etapa. A ordenação usa linhas e posição horizontal. Cada região recebe contexto vertical de três janelas, redimensionamento até 96×640, máscara e CTC guloso com confiança mínima de 0,5. Há um limite de 64 regiões. O redimensionamento embarcado pode arredondar pixels de forma diferente do OpenCV. A montagem dos tokens UTF-8 não aplica regras especiais de fórmulas LaTeX ou composição de jamo.

### HTTP em rede local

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
