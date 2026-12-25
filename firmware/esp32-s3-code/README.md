# Aplicação ESP-IDF para inferência TFLite

Este projeto é um esqueleto de aplicação ESP32-S3 para executar um FlatBuffer TFLite com TensorFlow Lite Micro e ESP-NN. O caso configurado atualmente é o detector de gatos YuNet-N, mas os pontos de integração são aplicáveis a outros modelos.

## Componentes

- `src/main.cpp`: inicialização, carregamento do modelo, resolver, arena, inferência, pós-processamento e API HTTP.
- `data/`: arquivos enviados para a partição LittleFS.
- `python/teste_inferencia.py`: cliente HTTP que processa todas as imagens de `python/imgs`, envia os tensores e abre um grid com os resultados.
- `CMakeLists.txt`: registra `common_components_yunet_tflite` e desativa localmente o rastreamento OPTRACE do TFLM.
- `platformio.ini`, `sdkconfig.defaults`, `sdkconfig.esp32s3`: alvo, memória, PSRAM e ESP-NN.
- `partitions.csv`: layout de flash; deve comportar firmware e LittleFS.

## Configuração atual do modelo

O firmware carrega `data/yunet_n_detector_int8.tflite` como `/littlefs/yunet_n_detector_int8.tflite`.

| Item | Valor |
| --- | --- |
| Entrada | RGB `int8 [1,320,320,3]`, 307.200 bytes |
| Quantização da entrada | escala `1/255`, zero-point `-128` |
| Saídas | nove tensores `int8`: classificação, caixas e objectness nos strides 8, 16 e 32 |
| Arena | 4 MiB, preferencialmente PSRAM |
| Pós-processamento | 2.100 posições, score `sigmoid(cls)*sigmoid(obj)` e NMS |

O firmware usa o mapeamento de índices deste FlatBuffer:

| Stride | Shape espacial | Índice cls | Índice bbox | Índice obj |
| --- | --- | --- | --- | --- |
| 8 | 40×40 | 2 | 8 | 3 |
| 16 | 20×20 | 1 | 0 | 6 |
| 32 | 10×10 | 5 | 7 | 4 |

Cada saída é desquantizada com sua própria escala e zero-point. As caixas retornadas estão em coordenadas 320×320. O limiar de score é 0,20; NMS usa IoU 0,45, as 1.000 melhores candidatas e até 100 detecções. Se o modelo for reexportado, confira novamente os índices.

Para outro modelo, substitua o FlatBuffer e revise juntos o contrato, o resolver, o pré-processamento, o pós-processamento e o JSON. Não mantenha constantes de YuNet por conveniência.

## ESP-NN e operadores

`CONFIG_NN_OPTIMIZED=y` seleciona as implementações ESP-NN para ESP32-S3. As convoluções, convoluções depthwise, pooling e softmax quantizados usam wrappers ESP-NN quando o tipo e as dimensões são suportados; operações restantes usam TFLM.

O resolver atual registra:

`PAD`, `CONV_2D`, `DEPTHWISE_CONV_2D`, `MAX_POOL_2D`, `RESIZE_NEAREST_NEIGHBOR` e `ADD`.

A escolha efetiva depende das características de cada tensor. Confirme no hardware por tempo de `Invoke`, mapa de símbolos e consumo de memória.

## API HTTP

- `GET /`: informações básicas.
- `GET /status`: estado e contrato da entrada/saídas.
- `POST /predict_bin`: recebe bytes RGB NHWC com o tamanho exato da entrada.

`/predict_bin` recebe 307.200 bytes RGB `uint8` em ordem NHWC, após resize direto para 320×320. O firmware converte cada pixel para `int8` subtraindo 128. `/status` distingue `input_dtype: int8` do modelo e `transport_dtype: uint8` do HTTP.

A resposta contém detecções, tempos, memória e hashes FNV-1a. `input_fnv1a` corresponde ao tensor após quantização; `cls_fnv1a`, `bbox_fnv1a` e `obj_fnv1a` correspondem à concatenação dos respectivos tensores nos strides 8, 16 e 32.

## Execução

Configure SSID e senha em `src/main.cpp`. Dentro desta pasta:

```bash
pio run -e esp32s3
pio run -e esp32s3 -t upload
pio run -e esp32s3 -t uploadfs
pio device monitor -e esp32s3
```

O modelo só fica disponível após `uploadfs`. A gravação do LittleFS atualiza o conteúdo da partição a partir de `data/`.

Para executar o cliente:

```bash
uv venv .venv
uv pip install --python .venv/bin/python numpy requests opencv-python matplotlib
ESP32_IP=192.168.3.22 .venv/bin/python python/teste_inferencia.py
```

Use `INPUT_IMAGE_DIR` para trocar a pasta de imagens e `OUTPUT_IMAGE_DIR` para trocar a pasta dos arquivos anotados.

## Memória e depuração

A arena deve ser dimensionada após `AllocateTensors`. O firmware registra arena usada, heap interno, PSRAM e tempos de cópia, `Invoke` e pós-processamento.

O OPTRACE compartilhado não é alterado. O CMake cria uma cópia gerada de `micro_graph.cc` somente para este projeto, sem os logs de rastreamento por operador. Se a estrutura do arquivo do TFLM mudar, a configuração falha para revisão.

## Checklist para um novo modelo

- confirmar tipo, shape, quantização e bytes;
- listar operadores do FlatBuffer;
- registrar somente esses operadores;
- confirmar suporte ESP-NN por tipo e dimensões;
- dimensionar arena e partições;
- implementar o pós-processamento da tarefa;
- atualizar `/status`, cliente e documentação;
- gravar firmware e LittleFS;
- medir e validar no dispositivo.


## comandos


ping -c 3 192.168.10.7 

uv run --with numpy --with requests --with opencv-python --with matplotlib python/teste_inferencia.py

INPUT_IMAGE_DIR=python/imgs/imgs_tt uv run --with numpy --with requests --with opencv-python --with matplotlib python/teste_inferencia.py