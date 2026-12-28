# ESP32-S3 v6 — OCR por HTTP com PP-OCRv6 Tiny Det W8A8 e Rec W16A16

O ESP32-S3 N16R8 mantém os dois modelos residentes, com pesos na flash e ESP-DL 3.3.18 em `MULTI_CORE`. O cliente envia RGB888 em 512×512. A placa detecta regiões de texto, retifica os recortes e reconhece cada trecho em 48×320. A placa processou [oito imagens por HTTP](python/results_adaptive_lines/results.txt) com divisão adaptativa de linhas, totalizando 38 regiões e 59 recortes.

## Gravação

Execute os comandos na pasta da v6. O [assembler](src/fixture.S) incorpora `data/detector.espdl` e os arquivos `recognizer.espdl` e `ctc.bin` da [v5](../esp32-s3-code-v5_ppocrv6/data/). Se já executou o teste offline, os modelos estão prontos. Para um clone novo, consulte [preparação dos modelos](#preparação-dos-modelos).

Sem `src/wifi_config.hpp`, o firmware tenta a rede de estação salva na NVS, inclusive a da v5 quando preservada. Se a rede estiver ausente ou precisar mudar, copie o [exemplo](src/wifi_config.hpp.example) e preencha `kWifiSsid` e `kWifiPassword` no arquivo local antes da compilação.

```bash
cp -n src/wifi_config.hpp.example src/wifi_config.hpp
```

O arquivo local é ignorado pelo Git. As credenciais dele ficam no firmware e têm prioridade sobre a NVS, sem substituir a rede salva. Use uma rede de confiança, pois o servidor HTTP na porta 80 não exige autenticação.

```bash
pio run -e esp32s3 -t clean
pio run -e esp32s3 -t upload
pio device monitor -b 115200
```

A gravação substitui a aplicação e dispensa `uploadfs`. Aguarde o IP na serial e a mensagem de início do servidor.

## Teste por Wi-Fi

Em outro terminal na pasta da v6, substitua o IP de exemplo pelo IP exibido. O primeiro comando de inferência testa somente [email.jpeg](../esp32-s3-code-v5_ppocrv6/python/imgs/email.jpeg).

```bash
export ESP32_IP=192.168.10.13
uv run --with numpy --with opencv-python-headless --with requests --with matplotlib --with pillow \
    python/teste_inferencia.py ../esp32-s3-code-v5_ppocrv6/python/imgs/email.jpeg
```

Para processar as oito imagens da v5 em sequência e registrar o log, execute sem argumentos de imagem.

```bash
set -o pipefail
export OUTPUT_IMAGE_DIR="python/results_adaptive_lines_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$OUTPUT_IMAGE_DIR"
uv run --with numpy --with opencv-python-headless --with requests --with matplotlib --with pillow \
    python -u python/teste_inferencia.py | tee "$OUTPUT_IMAGE_DIR/results.txt"
```

O [cliente](python/teste_inferencia.py) aceita `--ip`, caminhos individuais e as variáveis `ESP32_IP`, `INPUT_IMAGE_DIR` e `OUTPUT_IMAGE_DIR`. A saída padrão fica em `python/results_adaptive_lines/`. Cada PNG mostra os quadriláteros na imagem original, a transcrição e o score do detector. Quando falta espaço entre as regiões, a transcrição aparece em uma legenda numerada abaixo da imagem. O Matplotlib salva o painel em `resumo_ocr.png` e abre o gráfico em ambientes com interface gráfica. O JSON fica restrito à comunicação HTTP.

## Contrato HTTP

- `GET /` lista as rotas. `GET /status` informa o contrato de entrada, as arenas e a memória livre.
- `POST /predict_bin` recebe `application/octet-stream` com exatamente 786.432 bytes RGB888 em ordem HWC, sem cabeçalho. O cliente redimensiona com interpolação bilinear e centraliza sobre fundo branco. Um tamanho incorreto retorna HTTP 400.
- `num_detections` conta as regiões originais e `num_crops` conta as chamadas ao reconhecedor. Cada item de `detections` contém `text`, `crops`, `score` do detector, quatro pares `points` e limites `x1, y1, x2, y2` na imagem de 512×512. Uma imagem sem texto produz uma lista vazia e ambos os contadores em zero.
- `receive_us` mede o recebimento. `total_processing_us` soma preparo, DET, pós-processamento e reconhecimento com recortes e CTC. Exclui hashes e transmissão. Compare `psram_min`, `internal_min` e `largest_psram_block` entre requisições.
- O cliente verifica `input_fnv1a` sobre o tensor BGR INT8. Se encontrar `data/email.rgb` idêntico à imagem enviada e `data/expected.bin`, compara também `map_fnv1a` com a referência offline.

O servidor atende uma requisição por vez. A recepção grava diretamente no buffer RGB da PSRAM. O contexto de resultados e o espaço de trabalho do DBPostProcess são reservados antes do Wi-Fi e reutilizados. O servidor envia o JSON em partes.

## Fluxo e validação

1. A placa converte RGB para BGR, normaliza os canais e quantiza a entrada INT8 do detector com expoente −6.
2. O detector gera um mapa INT8 de 512×512 com expoente −7. O pós-processamento lê apenas a saída real do detector.
3. O [pós-processamento DB](src/db_postprocess.cpp) usa máscara compactada de 32 KiB, limiar de 0,2 e componentes de oito vizinhos. Calcula um retângulo orientado de área mínima por componente, exige score médio de 0,4 e expande com razão 1,4. A fila comporta 4.096 posições pendentes e o teste aceita até 128 caixas. Se ultrapassar um desses limites, o firmware informa o erro e encerra o teste.
4. Para linhas com largura superior a 14 vezes a altura, o [firmware](src/main.cpp) tenta dividir a largura em trechos de aproximadamente 12 alturas, com até quatro recortes por linha. Perto de cada divisão, procura um intervalo de baixo contraste vertical na orientação da caixa. Se nenhum intervalo atender ao critério, aquele corte é descartado. O limite de 128 recortes por imagem reserva ao menos um para cada região.
5. A placa retifica cada trecho por interpolação bilinear diretamente na entrada BGR INT16 de 48×320, com zeros à direita. Cada trecho dispõe de 40 passos de CTC. A resposta reúne os textos não vazios com um espaço e preserva o quadrilátero original. No terminal, `L03 [3×]` indica três chamadas ao reconhecedor para a terceira linha.

A [referência no PC](../../experimentos_esp_dl/PP-OCRv6_tiny_det_onnx/results_detection_512/email.png) tem quatro regiões. O mapa anterior apresentou 7.113 pixels ativos e zero diferenças em relação ao ESP-PPQ. Confira os dois indicadores separadamente. O algoritmo embarcado usa componentes conectados e expansão geométrica, por isso pode diferir do OpenCV e do Pyclipper nas bordas e nos contornos internos.

## Resultados do OCR offline em email.jpeg

Nos quatro ciclos a placa detectou as mesmas quatro regiões e produziu a mesma transcrição. O mapa INT8 coincidiu com a referência nos 262.144 pixels. A máscara teve 7.113 pixels ativos, sem divergências.

| Linha | Score do detector | Texto reconhecido |
|---|---:|---|
| 01 | 0,879 | Coe Lira, tudo certo? |
| 02 | 0,846 | Então, eu queria te dar um aviso. |
| 03 | 0,895 | Essas aulas tão brabas. |
| 04 | 0,940 | Abraçãol |

Na última linha, a palavra esperada era `Abração`. A imagem contém um cursor vertical imediatamente após o texto, uma possível causa do `l` adicional. O score mede a detecção da região, não a confiança na transcrição.

### Latência

A carga única levou 384,545 ms para o detector e 92,543 ms para o reconhecedor. O primeiro ciclo de OCR levou 7,508 s. As médias abaixo usam os ciclos 2 a 4 da v6 e uma execução registrada da [v5 com NMS 0,35 sem margens](../esp32-s3-code-v5_ppocrv6/python/results_letterbox_nms035/results.txt), excluindo o recebimento HTTP.

| Etapa | v5 em 640×640 | v6 em 512×512 |
|---|---:|---:|
| Regiões | 16 palavras | 4 linhas |
| Preparo da entrada | 200,16 ms | 50,62 ms |
| Detector | 2.515,50 ms | 4.069,84 ms |
| Pós-processamento | 29,55 ms | 85,73 ms |
| Recortes, reconhecimento e CTC | 13.157,20 ms | 3.288,70 ms |
| **Tempo de processamento** | **15.902,42 ms** | **7.494,89 ms** |

O detector da v6 levou mais tempo, mas o número de chamadas ao reconhecedor caiu de 16 para quatro. O processamento foi **2,12× mais rápido** nessa imagem. A v5 sem margens leu `Abração` corretamente. A [v5 com margens adaptativas](../esp32-s3-code-v5_ppocrv6/python/results_adaptive_margin/results.txt) também produziu `Abraçãol`. As resoluções, os detectores e os recortes diferem entre versões.

### Memória

As arenas do detector e do reconhecedor ocuparam 6.529.056 e 558.880 bytes, respectivamente. Os valores abaixo estão em bytes.

| Momento | SRAM livre | PSRAM livre | Maior bloco de PSRAM |
|---|---:|---:|---:|
| Antes dos modelos | 341.499 | 8.386.156 | 8.257.536 |
| Detector carregado | 282.971 | 1.812.912 | 1.769.472 |
| Dois modelos residentes | 256.795 | 1.232.396 | 1.179.648 |
| RGB reservado | 256.795 | 445.960 | 417.792 |
| Fim de cada ciclo | 256.535 | 333.592 | 303.104 |

Os mínimos históricos foram 222.679 bytes de SRAM e **255.764 bytes de PSRAM**. A memória livre ao fim de cada ciclo permaneceu estável nas quatro execuções.

## Referência HTTP antes da divisão

O [teste anterior](python/results_http/results.txt) somou 38 regiões, 38 recortes e 66,898 s de OCR nas oito imagens, excluindo a recepção. Os mínimos foram 131.659 bytes de SRAM e 222.236 bytes de PSRAM.

Na nova execução, confira se `email.jpeg` mantém quatro linhas, quatro recortes e mapa `650ab0b3`. Compare as transcrições de `image_livro_3.png`, `image_livro_4.png` e `test.png` com o texto original e registre o custo dos recortes adicionais. A divisão ocorre após a detecção, portanto as 38 regiões e os hashes dos mapas devem permanecer iguais com as mesmas entradas.

## Referências anteriores na placa

- Detector isolado em 512×512 com arena de 6.529.056 bytes e média de 4.077.627 µs.
- Modelos residentes com entradas independentes, antes da reserva RGB, com 1.120.028 bytes livres de PSRAM após o aquecimento. DET levou 4.070.125 µs e REC com CTC levou 784.791 µs para o recorte de `tudo`.

## Preparação dos modelos

Se faltarem os arquivos do reconhecedor, siga a [preparação da v5](../esp32-s3-code-v5_ppocrv6/README.md#gravação). Para o detector, siga a [exportação W8A8 em 512×512](../../experimentos_esp_dl/PP-OCRv6_tiny_det_onnx/README.md#reprodução). Depois, na pasta da v6, copie o detector exportado.

```bash
../../experimentos_esp_dl/PP-OCRv6_tiny_det_onnx/venv/bin/python python/prepare_test.py --model-only
```

O teste HTTP dispensa a imagem e o mapa de referência na flash. Para gerar esses arquivos opcionais no PC, execute o mesmo script sem `--model-only`. Isso recalibra o grafo em memória.
