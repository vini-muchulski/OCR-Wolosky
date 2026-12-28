# TinyML no ESP32-S3 com ESP-DL

Use este guia para escolher uma arquitetura, exportar um modelo para `.espdl` e medir qualidade, memória e latência no dispositivo. O [guia de otimização de batch](OPTIMIZE_BATCH.md) cobre o treinamento na GPU. Aqui, o critério de escolha é o desempenho da aplicação na placa, com os periféricos reais ativos.

**Sequência recomendada** — defina os limites do produto → exporte um protótipo pequeno → valide o ONNX FP32 → calibre com dados reais → compare precisões → teste na placa → otimize o gargalo medido.

- **ESP-PPQ** roda no computador, quantiza o grafo e exporta o arquivo `.espdl`.
- **ESP-DL** roda no ESP32-S3, carrega o modelo e executa seus operadores.
- **Exemplo reutilizável** — classificador RGB de 96×96, uma entrada e uma saída. Para outras tarefas, adapte o contrato, a métrica e o pós-processamento. Os exemplos são modelos de implementação. As medições reais do OCR estão no fim do guia.

| Se você já tem… | Comece por |
|---|---|
| Uma ideia ou arquitetura | [Orçamento e operadores](#1-antes-de-treinar) |
| Pesos treinados | [Ambiente e ONNX](#3-ambiente-e-onnx) |
| Um ONNX FP32 validado | [Calibração e exportação](#4-calibração-e-exportação-com-esp-ppq) |
| Um arquivo `.espdl` para S3 | [Firmware](#5-executar-no-esp32-s3) e [validação](#6-decidir-se-a-exportação-está-pronta) |
| Um modelo em execução | [Medições e otimização](#7-otimizar-com-medições-na-placa) |

## 1. Antes de treinar

Defina uma configuração de referência e os limites de aceitação. Preencha a tabela para o seu projeto antes de escolher o modelo.

| Decisão | Registrar |
|---|---|
| Dispositivo | Módulo, CPU, flash, tamanho da partição da aplicação, PSRAM, frequência e modo dos barramentos |
| Operação | Sensor, frequência de amostragem, Wi-Fi, câmera, áudio, tarefas simultâneas e alimentação |
| Qualidade | Métrica principal, limite de perda em relação ao FP32 e desempenho mínimo nas classes críticas |
| Tempo | Latência p95 por entrada, vazão sustentada e tempo de inicialização |
| Memória | Pico de SRAM interna e PSRAM, maior bloco livre, margem para DMA e pilhas |
| Energia | Quando relevante, energia por inferência e consumo no ciclo completo, incluindo espera e transmissão |

Um classificador sequencial a 5 quadros/s dispõe de **200 ms por quadro** para captura, preparo, inferência e decisão. Se as demais etapas consomem 65 ms, sobram 135 ms para o modelo. Meça também o p95 do fluxo completo.

### Escolha da arquitetura

Consulte a [matriz de operadores do ESP-DL](https://github.com/espressif/esp-dl/blob/master/operator_support_state.md) e confirme as restrições da versão instalada. Verifique o grafo ONNX exportado, incluindo atributos, grupos, strides, dilatação, eixos e tipos. Uma camada do framework pode gerar vários operadores.

| Tarefa | Primeiro protótipo | Métrica e risco principal |
|---|---|---|
| Classificação | CNN compacta, redução espacial progressiva, Global Average Pooling e camada linear | Acurácia, macro-F1 e recall por classe. Evite um `Flatten` enorme antes da camada linear. |
| Detecção | Cabeça pequena, saídas por escala, decodificação e NMS no firmware | mAP, recall de objetos pequenos e falsos positivos por imagem. Cronometre o pós-processamento. |
| Segmentação | Encoder compacto e decoder com poucos canais | IoU/Dice por classe. Meça o pico das conexões de salto e da saída em alta resolução. |
| OCR | Entrada com altura fixa, largura limitada e CTC guloso | CER, acerto exato e tempo por recorte. Verifique se os passos temporais comportam repetições de caracteres. |
| Áudio e sensores | Janela fixa, CNN temporal ou espectrograma compacto | Falsos alarmes por hora, recall e atraso. Inclua a extração de atributos e a sobreposição das janelas. |

**Faça uma exportação piloto antes de um treino longo.** Use uma arquitetura inicializada ou um checkpoint curto para verificar operadores, dimensões e alocação. Use os pesos treinados e dados representativos para avaliar qualidade. Compare convolução convencional e depthwise na placa quando ambas fizerem sentido. Menos MACs podem vir acompanhados de mais tráfego de memória.

### Estimativas rápidas de memória

- Pesos densos ≈ parâmetros × bytes por peso. Some vieses, tabelas, metadados, alinhamento e código ao estimar flash.
- Tensor denso = produto das dimensões × bytes por elemento. INT8 ocupa 1 byte, INT16 ocupa 2 e FP32 ocupa 4.
- Pico de RAM depende dos tensores simultaneamente vivos, áreas temporárias, cópias de pesos, buffers dos periféricos e pilhas. Buffers podem ser reutilizados entre camadas. Meça a alocação real, inclusive quando várias ativações precisam coexistir.

Um mapa `[1,160,160,32]` ocupa 800 KiB em INT8 e 1.600 KiB em INT16. Reduzir ambos os lados pela metade reduz esse mapa a um quarto. Em OCR, a saída `[1,40,6906]` sozinha ocupa 552.480 bytes em INT16. Reduzir o vocabulário exige remapear a cabeça, os índices e o decodificador.

## 2. Contrato de dados e treinamento

Mantenha junto ao modelo uma descrição versionada do contrato. O exemplo das seções seguintes usa estes valores.

| Campo | Exemplo |
|---|---|
| Entrada ONNX | `float32 [1,3,96,96]`, NCHW, uma imagem RGB |
| Geometria | Redimensionamento bilinear direto para 96×96, sem margem |
| Normalização externa | `pixel / 255.0`, intervalo [0, 1] |
| Saída | Logits `[1,K]`, classes numeradas de 0 a K−1, decisão por `argmax` |
| Placa | Confirmar layout, dtype e expoentes no `.info` e nos tensores de execução |
| Referência | Uma entrada conhecida, valores pré-processados, saída esperada e versão da lista de classes |

Em detecção, registre escala, margens e transformação inversa das caixas. Em áudio, registre frequência, janela, passo, FFT, filtros e escala logarítmica. Se a normalização já estiver no grafo, evite aplicá-la de novo no cliente ou firmware.

1. Separe treino, validação e teste por origem, pessoa, cena ou dispositivo quando houver amostras correlacionadas. Reserve um subconjunto do treino para calibração.
2. Escolha batch, taxa de aprendizado e número de atualizações conforme [OPTIMIZE_BATCH.md](OPTIMIZE_BATCH.md). O batch de treino é independente do **batch de inferência 1** usado no ESP-DL.
3. Meça a referência em modo de inferência, com Dropout desativado e estatísticas de BatchNorm congeladas. Se treinou com BF16/FP16, recarregue os pesos em uma cópia FP32 e valide a conversão. Em Keras, confira também a política de precisão das camadas reconstruídas.
4. Preserve checkpoint, conjunto de classes, parâmetros do sensor e pré-processamento. Compare candidatos quantizados ainda durante o desenvolvimento, em especial quando os logits têm grande amplitude.

## 3. Ambiente e ONNX

O projeto OCR usou Linux, Python 3.11, ESP-PPQ 1.3.18, ESP-DL 3.3.18 e ESP-IDF 5.5.0. Fixe as versões efetivamente usadas em cada projeto. Mantenha o ambiente de exportação separado do ambiente gerenciado pelo ESP-IDF.

```bash
uv venv venv --python 3.11
source venv/bin/activate
uv pip install --torch-backend cpu torch esp-ppq==1.3.18 onnx==1.19.1 onnxruntime onnxsim onnxscript numpy pillow
uv pip check
uv pip freeze > requirements-export.txt
```

Para reproduzir o OCR neste repositório, use o [ambiente completo do experimento](../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/requirements.txt). Em um projeto novo, os próximos exemplos usam a seguinte estrutura.

```text
projeto/
├── model.onnx
├── export.py
├── calibration/          imagens representativas do treino
├── validation/           subpastas 0/, 1/, ... com imagens rotuladas
├── artifacts/            saídas do exportador
└── firmware/             projeto ESP-IDF
```

### Arquitetura piloto opcional

Para testar a cadeia de ferramentas antes do treino, este classificador reduz a resolução de 96 para 48, 24 e 12 pixels. O maior mapa de saída das convoluções ocupa 36 KiB em INT8. O pooling global reduz a entrada da camada final de 9.216 para 64 valores. Ajuste `classes` e use os mesmos índices do conjunto de dados.

```python
from torch import nn

classes = 4
model = nn.Sequential(
    nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
    nn.BatchNorm2d(16),
    nn.ReLU(),
    nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
    nn.BatchNorm2d(32),
    nn.ReLU(),
    nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
    nn.BatchNorm2d(64),
    nn.ReLU(),
    nn.AdaptiveAvgPool2d(1),
    nn.Flatten(),
    nn.Linear(64, classes),
)
```

Pesos aleatórios servem apenas para testar o caminho até a placa. Para medir qualidade, treine o modelo ou carregue o checkpoint antes do bloco seguinte. Como primeiro experimento, mantenha a arquitetura fixa e compare duas resoluções em modelos treinados com o mesmo protocolo. Atualize a entrada, o pré-processamento e o teste do firmware em conjunto.

### Obter o ONNX FP32

Se já tiver um ONNX FP32, siga para a verificação. Em PyTorch, com os pesos carregados em `model`, exporte uma cópia em modo de inferência. O opset 18 é um ponto de partida para este exemplo. Selecione o opset conforme os operadores gerados e o suporte das ferramentas.

```python
from copy import deepcopy

import torch

reference = deepcopy(model).cpu().float().eval()
example = torch.zeros(1, 3, 96, 96)
torch.onnx.export(
    reference,
    (example,),
    "model.onnx",
    input_names=["image"],
    output_names=["logits"],
    opset_version=18,
    dynamo=True,
    external_data=False,
)
```

A Espressif também oferece `espdl_quantize_torch`. Para TensorFlow/Keras e PaddlePaddle, converta a versão de inferência para ONNX, por exemplo com [tf2onnx](https://github.com/onnx/tensorflow-onnx) ou [Paddle2ONNX](https://github.com/PaddlePaddle/Paddle2ONNX). Confira se a conversão preservou NHWC ou inseriu transposições. Use o [exportador do PyTorch](https://docs.pytorch.org/docs/stable/onnx.html) de uma versão compatível com o seu ambiente.

### Verificar antes de quantizar

```python
import onnx
import onnxruntime as ort

graph = onnx.load("model.onnx")
onnx.checker.check_model(graph)
print(sorted({node.op_type for node in graph.graph.node}))
session = ort.InferenceSession("model.onnx", providers=["CPUExecutionProvider"])
for tensor in session.get_inputs() + session.get_outputs():
    print(tensor.name, tensor.shape, tensor.type)
```

Compare as saídas do framework e do ONNX Runtime em entradas reais idênticas. Registre erro absoluto máximo, decisões que mudaram e a métrica da tarefa. Corrija divergências antes da quantização. Repita a comparação após simplificação ou alterações no grafo.

- Fixe o batch em 1 e, para o primeiro projeto, use dimensões estáticas. Inspecione `Reshape`, `Transpose`, `Resize` e operadores dependentes do tamanho da entrada.
- Remova Softmax final somente se o consumidor usar exclusivamente a ordem dos logits no mesmo eixo. Preserve a função ou reproduza-a fora do modelo para probabilidades e limiares probabilísticos.
- Trabalhe sobre cópias. No ESP-PPQ 1.3.18, `espdl_quantize_onnx` pode salvar o grafo simplificado no caminho de entrada. O exemplo abaixo pressupõe um ONNX autocontido. Para pesos externos, preserve também os arquivos auxiliares e os caminhos relativos.

## 4. Calibração e exportação com ESP-PPQ

Comece com 128–256 amostras representativas e repita com outro subconjunto para medir estabilidade. É uma sugestão inicial. Inclua variações de iluminação, fundo, distância, classes raras, silêncio ou ruído conforme o sensor. Para modelos em cascata, inclua exemplos reais da etapa anterior, como recortes imperfeitos de um detector.

Use o pré-processamento de produção, sem aumentos aleatórios de treino. Não alimente a calibração FP32 com bytes INT8 já quantizados. Com batch 1, um passo de calibração corresponde a uma amostra. O exemplo limita a calibração a 8–512 passos para reproduzir o fluxo deste projeto.

| `quant_type` | Uso no ESP32-S3 |
|---|---|
| `w8a8` | Primeiro candidato para reduzir memória e latência. Pesos e ativações de 8 bits nas operações quantizadas. |
| `w8a16` | Avaliar quando as ativações perdem resolução. Pesos INT8 e ativações INT16 em operações compatíveis com pesos estáticos. Algumas operações, como depthwise, podem usar INT16. |
| `w16a16` | Referência de maior precisão inteira para investigar perda de qualidade. Verifique o custo das ativações e da saída. |
| `none` | Exportação FP32 para diagnóstico. Verifique a cobertura de operadores antes de considerar execução no dispositivo. |

O [guia de quantização da Espressif](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_quantize_model.html) detalha as combinações por operador. Use explicitamente `target="esp32s3"`. Artefatos exportados para outro alvo podem usar estratégias de quantização e arredondamento diferentes.

### Exemplo completo de `export.py` para classificação

O exemplo lê imagens diretamente de `calibration/` e valida com `validation/<índice da classe>/*`. Confirme que os índices coincidem com os do treinamento. O ONNX deve ter uma entrada e uma saída FP32 no contrato da seção 2. Ajuste `preprocess`, `SHAPE` e a avaliação ao reutilizar em outra tarefa.

```python
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import onnx
import onnxruntime as ort
import torch
from esp_ppq import TorchExecutor
from esp_ppq.api import espdl_quantize_onnx
from PIL import Image

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "model.onnx"
OUT = ROOT / "artifacts"
SHAPE = [1, 3, 96, 96]


def preprocess(path):
    with Image.open(path) as source:
        image = source.convert("RGB").resize((SHAPE[3], SHAPE[2]), Image.Resampling.BILINEAR)
    pixels = np.asarray(image, dtype=np.float32) / 255.0
    return torch.from_numpy(pixels.transpose(2, 0, 1).copy())


def images(pattern):
    return sorted(p for p in ROOT.glob(pattern) if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


def main(mode):
    calibration = images("calibration/*")
    validation = images("validation/*/*")
    if not 8 <= len(calibration) <= 512 or not validation:
        raise ValueError("Confira calibration/ e validation/<classe>/")
    onnx.checker.check_model(str(SOURCE))
    session = ort.InferenceSession(str(SOURCE), providers=["CPUExecutionProvider"])
    entry, = session.get_inputs()
    output, = session.get_outputs()
    if entry.shape != SHAPE or entry.type != "tensor(float)":
        raise ValueError("Entrada incompatível com o classificador")
    if output.type != "tensor(float)" or len(output.shape) != 2 or output.shape[0] != 1:
        raise ValueError("Esperada uma saída FP32 [1,K]")

    OUT.mkdir(exist_ok=True)
    target = OUT / f"classifier_esp32s3_{mode}.espdl"
    loader = torch.utils.data.DataLoader([preprocess(p) for p in calibration], batch_size=1)
    sample = preprocess(validation[0]).unsqueeze(0)
    rgb = sample[0].permute(1, 2, 0).numpy()
    np.rint(rgb * 255).astype(np.uint8).tofile(OUT / "sample.rgb")
    with TemporaryDirectory() as temp:
        work = shutil.copy(SOURCE, temp)
        graph = espdl_quantize_onnx(
            onnx_import_file=work,
            espdl_export_file=str(target),
            calib_dataloader=loader,
            calib_steps=len(loader),
            input_shape=SHAPE,
            inputs=[sample],
            target="esp32s3",
            quant_type=mode,
            device="cpu",
            error_report=mode != "none",
            export_test_values=True,
        )

    executor = TorchExecutor(graph=graph, device="cpu")
    fp_hits = ppq_hits = changes = 0
    for path in validation:
        x = preprocess(path).unsqueeze(0)
        y = session.run(None, {entry.name: x.numpy()})[0]
        z = executor.forward(inputs=x)[0]
        label = int(path.parent.name)
        if tuple(z.shape) != y.shape or y.shape[1] < 2 or not 0 <= label < y.shape[1]:
            raise ValueError(f"Saída ou classe inválida para {path}")
        if not np.isfinite(y).all() or not torch.isfinite(z).all():
            raise ValueError(f"Saída não finita para {path}")
        fp = int(y.argmax(axis=1).item())
        ppq = int(z.argmax(dim=1).item())
        if path == validation[0]:
            print(f"Amostra={path.name} classe={label} ONNX={fp} PPQ={ppq}")
        fp_hits += fp == label
        ppq_hits += ppq == label
        changes += fp != ppq
    n = len(validation)
    print(target, target.stat().st_size, "bytes")
    print(f"N={n} ONNX={fp_hits/n:.2%} PPQ={ppq_hits/n:.2%} decisões diferentes={changes}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in {"w8a8", "w8a16", "w16a16", "none"}:
        raise SystemExit("Uso: python export.py {w8a8,w8a16,w16a16,none}")
    main(sys.argv[1])
```

```bash
python export.py w8a8
python export.py w8a16
python export.py w16a16
python export.py none
```

O arquivo `artifacts/sample.rgb` contém os pixels RGB redimensionados do primeiro exemplo de validação, em HWC, sem cabeçalho. Mantenha a mesma lista de imagens e ordem em cada execução. Em entradas grandes, substitua a lista pré-carregada por um `Dataset` que leia sob demanda. Para várias entradas, adapte o loader, `inputs` e a avaliação para todas as entradas, respeitando ordem, nomes e tipos.

- **`.espdl`** — binário do dispositivo. Com `export_test_values=True`, incorpora entrada e saída de teste. Use uma amostra sem dados sensíveis. Gere a versão final sem esses vetores se o tamanho importar e repita o teste funcional.
- **`.info`** — grafo exportado, nomes, dimensões, tipos, expoentes e dados para depuração. Confira a ordem dos canais e os eixos após a conversão.
- **`.json`** — configuração de quantização quando gerada. Arquive com o ONNX, versões, listas de amostras, métricas e identificador do firmware.

O `TorchExecutor` mede a simulação do grafo PPQ na CPU. A próxima etapa verifica o binário no dispositivo.

## 5. Executar no ESP32-S3

O exemplo usa um projeto ESP-IDF com o componente `main/`, pesos mapeados na flash e um vetor de teste embutido. Adapte o nome da pasta para `src/` nos projetos PlatformIO como a v5. Use uma partição de aplicação que comporte o firmware completo e habilite a PSRAM conforme o módulo da placa. Confira a memória detectada no boot. Na v5, o projeto reservou 16 KiB para a pilha da tarefa principal (`CONFIG_ESP_MAIN_TASK_STACK_SIZE=16384`). Meça a folga da pilha na sua aplicação.

### Preparar o projeto e incorporar o modelo

Se ainda não houver um projeto, crie um com `idf.py create-project firmware` no terminal do ESP-IDF. Substitua o exemplo de `main/` pelos arquivos abaixo. Mantenha o `CMakeLists.txt` da raiz gerado pelo ESP-IDF. Na raiz do projeto de ML, copie a variante W8A8 e a imagem de teste gerada por `export.py`. Se usar um modelo próprio sem os vetores de teste, adapte a entrada e retire `model.test()` conforme explicado abaixo.

```bash
mkdir -p firmware/data
cp artifacts/classifier_esp32s3_w8a8.espdl firmware/data/model.espdl
cp artifacts/sample.rgb firmware/data/sample.rgb
```

**`firmware/main/idf_component.yml`**

```yaml
dependencies:
  espressif/esp-dl: "==3.3.18"
```

**`firmware/main/CMakeLists.txt`**

```cmake
idf_component_register(SRCS "main.cpp" "assets.S" PRIV_REQUIRES esp_timer)
target_compile_options(${COMPONENT_LIB} PRIVATE
    "$<$<COMPILE_LANGUAGE:ASM>:-Wa,-I,${PROJECT_DIR}>")
set_property(SOURCE assets.S APPEND PROPERTY OBJECT_DEPENDS
    "${PROJECT_DIR}/data/model.espdl" "${PROJECT_DIR}/data/sample.rgb")
```

**`firmware/main/assets.S`** mantém o início do modelo alinhado em 16 bytes. O segundo bloco é apenas para o teste de integração do pré-processamento.

```asm
.section .rodata.tinyml,"a",@progbits
.balign 16
.global model_data
model_data:
.incbin "data/model.espdl"

.balign 16
.global sample_rgb
sample_rgb:
.incbin "data/sample.rgb"
.if (. - sample_rgb) != 96 * 96 * 3
.error "Tamanho inesperado de sample.rgb"
.endif
```

### Interpretar tensores e validar uma entrada real

No ESP32-S3, o fluxo de quantização simétrica por tensor do ESP-DL representa a escala como potência de dois. Para um tensor inteiro de expoente `e` e um valor real `x` já normalizado:

```text
escala = 2^e
q      = saturar(floor(x / escala + 0,5), mínimo, máximo)
x_aprox = q × escala
```

Use os limites do dtype. Para INT8, o intervalo é [−128, 127]. Para INT16, [−32768, 32767]. Com `e = −7`, `x = 0,5` vira 64 e `x = 1` satura em 127 para INT8. A convenção `ROUND_HALF_UP` do alvo arredonda empates para cima, inclusive os negativos. Não reutilize o zero point de um TFLite. Confira cada expoente na exportação atual.

**`firmware/main/main.cpp`** pressupõe entrada INT8 NHWC `[1,96,96,3]`, saída INT8 `[1,K]` e pixels RGB já redimensionados. O teste embutido verifica o modelo. A segunda inferência também exercita a normalização e a quantização implementadas no dispositivo.

```cpp
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "dl_model_base.hpp"
#include "esp_timer.h"

extern "C" {
extern const char model_data[];
extern const uint8_t sample_rgb[];
}

extern "C" void app_main()
{
    static dl::Model model(model_data, fbs::MODEL_LOCATION_IN_FLASH_RODATA, 0,
                           dl::MEMORY_MANAGER_GREEDY, nullptr, false);
    if (!model.is_built() || model.test() != ESP_OK) {
        printf("Falha na carga ou no teste do modelo\n");
        return;
    }

    auto *input = model.get_input();
    auto *output = model.get_output();
    if (!input || !output || input->get_dtype() != dl::DATA_TYPE_INT8 ||
        output->get_dtype() != dl::DATA_TYPE_INT8 ||
        input->get_shape() != std::vector<int>{1, 96, 96, 3} ||
        output->get_shape().size() != 2 || output->get_shape()[0] != 1 ||
        output->get_shape()[1] < 2) {
        printf("Contrato de entrada ou saída incompatível\n");
        return;
    }

    int8_t *dst = input->get_element_ptr<int8_t>();
    const float factor = std::ldexp(1.0f, -input->get_exponent()) / 255.0f;
    for (int i = 0; i < input->get_size(); ++i) {
        const float q = std::floor(sample_rgb[i] * factor + 0.5f);
        dst[i] = static_cast<int8_t>(std::clamp(q, -128.0f, 127.0f));
    }

    const int64_t start = esp_timer_get_time();
    model.run(dl::RUNTIME_MODE_SINGLE_CORE);
    const long long elapsed = esp_timer_get_time() - start;
    const int8_t *scores = output->get_element_ptr<int8_t>();
    const int best = std::max_element(scores, scores + output->get_size()) - scores;
    printf("classe=%d tempo_us=%lld exp_in=%d exp_out=%d\n",
           best, elapsed, input->get_exponent(), output->get_exponent());
}
```

No diretório `firmware/`, com o ambiente do ESP-IDF ativo, selecione o alvo uma vez, ajuste a placa e grave o teste.

```bash
idf.py set-target esp32s3
idf.py menuconfig
idf.py build
idf.py flash monitor
```

Compare `classe` com a previsão PPQ da amostra salva. Essa amostra já chega redimensionada. Uma coincidência de classe é uma verificação inicial. Para investigar diferenças, exporte os tensores e compare seus valores. Verifique também a ordem de classes e a imagem do sensor antes do redimensionamento.

- `model.test()` exige o modelo exportado com `export_test_values=True`. Remova essa chamada ao gerar um artefato sem os vetores. Retire também a imagem de teste do assembler, das dependências do CMake e do código ao conectar o sensor.
- Para W16A16 ou W8A16, confira **cada** dtype real e adapte validação, ponteiros e saturação. Em redes com várias saídas, consulte `get_inputs()` e `get_outputs()` por nome. O [guia de inferência](https://docs.espressif.com/projects/esp-dl/en/latest/tutorials/how_to_run_model.html) descreve os tensores da API.
- `argmax` inteiro é válido se os escores comparados tiverem a mesma escala positiva e o mesmo deslocamento. Para probabilidades, regressão e decodificação de caixas, restaure a escala apropriada para cada saída.
- Na aplicação final, inicialize uma vez, preencha a entrada a cada quadro, execute e consuma a saída antes de reutilizar os buffers. Serialize o acesso quando mais de uma tarefa compartilhar o modelo.

## 6. Decidir se a exportação está pronta

Compare todas as variantes no mesmo conjunto de validação. Reserve o teste final para a configuração escolhida. Se a qualidade cair, descubra a primeira etapa que mudou.

| Comparação | Verificação | Se houver divergência |
|---|---|---|
| Framework → ONNX FP32 | Mesmos valores de entrada, logits e métricas | Modo de inferência, BatchNorm, layout, normalização, opset e simplificação |
| ONNX FP32 → PPQ FP32 | Mesma tarefa e mesmo pós-processamento | Inspecionar conversão de operadores e eixos antes de calibrar |
| PPQ FP32 → PPQ quantizado | Métrica global e por classe, saturação e empates | Revisar calibração, testar W16A16 e localizar camadas sensíveis |
| PPQ → `.espdl` na placa | `model.test()` e entradas conhecidas | Alvo, versão, pesos, expoentes, arredondamento e layout |
| Entrada preparada → sensor real | Tensor após pré-processamento no PC e na placa | RGB/BGR, interpolação, orientação, padding, janela e escala |
| Modelo isolado → aplicação | Métrica final e latência com periféricos | Recortes, limiares, filas, cópias e contenção por memória |

Um hash diferente identifica bytes diferentes. Para medir o impacto, alinhe layout e tipo, compare a fração de elementos diferentes, o erro absoluto médio e máximo e quantas decisões mudaram. Separe empates de `argmax`, saturação nos extremos e mudanças próximas do limiar. Um relatório numérico por camada serve para localizar erros. A decisão final depende da métrica do produto.

### Se INT8 perder qualidade

1. Compare a distribuição dos dados de produção com a calibração. Meça os casos difíceis separadamente e confira normalização e faixa das ativações.
2. Use `error_report=True` para escolher candidatos. Erro alto na saída pode se acumular a partir de camadas anteriores. Promova uma operação ou um bloco por vez e repita a avaliação.
3. Se W16A16 recuperar a qualidade, use essa referência para procurar uma combinação mais barata. Exemplo de precisão mista no ESP-PPQ 1.3.18, antes da chamada de exportação:

```python
from esp_ppq import QuantizationSettingFactory
from esp_ppq.api import get_target_platform

setting = QuantizationSettingFactory.espdl_setting()
setting.dispatching_table.append(
    "nome_exato_da_operacao",
    get_target_platform("esp32s3", quant_type="w16a16"),
)
```

Passe `setting=setting` e `quant_type="w8a8"` a `espdl_quantize_onnx`. Substitua o nome pelo da operação no grafo preparado e confirme no `.info` se a mudança foi aplicada. Fusões e conversões entre precisões também têm custo. Se a PTQ continuar insuficiente, avalie treinamento consciente de quantização (QAT) compatível com o alvo ou redesenhe a camada sensível.

## 7. Otimizar com medições na placa

Separe inicialização, leitura do sensor, preparo, `model.run()`, decodificação e comunicação. Use anotações de tempo com `esp_timer_get_time()` fora das impressões seriais. Guarde a primeira execução separadamente. Como protocolo inicial, aqueça o modelo e repita a mesma sequência por pelo menos 100 inferências, alternando a ordem das variantes. Registre mediana e p95 com a mesma frequência da CPU, configuração de memória e carga de periféricos.

| Pergunta | Como medir |
|---|---|
| Qual camada domina? | `model.profile_module(true)` ordena por latência. Preencha a entrada antes de chamar. Em ESP-DL 3.3.18, o perfil por operador usa `SINGLE_CORE` internamente. |
| O segundo núcleo ajuda? | Cronometre `run` explicitamente com `dl::RUNTIME_MODE_SINGLE_CORE`, `dl::RUNTIME_MODE_AUTO` e `dl::RUNTIME_MODE_MULTI_CORE`. Confira as saídas e o p95 sob carga. |
| Os pesos cabem? | Compare `param_copy=false` e `true`. Para pesos em flash mapeada, confira `CONFIG_SPIRAM_RODATA`. Meça no alvo o custo de leitura e a PSRAM livre. |
| Quanto ocupa o modelo? | `model.profile_memory()` detalha o uso do ESP-DL. Meça também a aplicação antes da carga, após inicializar periféricos e depois da primeira inferência. |
| Há espaço para alocações grandes? | Use `heap_caps_get_free_size`, `heap_caps_get_minimum_free_size` e `heap_caps_get_largest_free_block` separando `MALLOC_CAP_INTERNAL \| MALLOC_CAP_8BIT` e `MALLOC_CAP_SPIRAM \| MALLOC_CAP_8BIT`. |
| O processamento cresce com a cena? | Para modelos em cascata, registre caixas por imagem, tempo por recorte e tempo por imagem. Calcule a média por recorte dividindo o tempo acumulado pelo total de recortes. |

Examine uma variável de cada vez. Se o pico vier de ativações, teste resolução, canais iniciais e conexões de salto. Se a última projeção dominar, revise classes ou dimensões. Se a CPU gastar tempo no preparo, compare uma tabela de conversão dos 256 níveis de pixel com o cálculo em ponto flutuante e confirme igualdade dos tensores.

### Ficha de comparação para copiar

| Versão e modo | Métrica de validação | Flash da aplicação | Mín. SRAM livre | Mín. PSRAM livre | Inferência p50 / p95 | Ponta a ponta p95 |
|---|---:|---:|---:|---:|---:|---:|
| W8A8 | — | — | — | — | — | — |
| W8A16 | — | — | — | — | — | — |
| W16A16 | — | — | — | — | — | — |
| Mista | — | — | — | — | — | — |

Elimine variantes que ultrapassem algum limite obrigatório da seção 1. Entre as restantes, escolha a de menor custo para o produto e registre a razão. Repita o teste com o firmware final, sem instrumentação pesada e com câmera, Wi-Fi ou áudio em uso.

## 8. Caso real — PP-OCRv6 Tiny Rec

A quantização do OCR mostra por que vale medir a qualidade antes de investir em otimização de kernels. O experimento usou 256 recortes de treino para calibração e 1.000 recortes anotados de validação do TextOCR, com seed 42 e vocabulário comum à referência MobileNetV2.

| Modelo no PC | CER ↓ | Acerto exato ↑ | Bytes do `.espdl` |
|---|---:|---:|---:|
| MobileNetV2 v4 INT8 (LiteRT) | 30,46% | 50,50% | — |
| PP-OCRv6 FP32 (PPQ) | 24,86% | 58,70% | 4.468.192 |
| PP-OCRv6 W8A8 (PPQ) | 99,60% | 0,00% | 1.202.416 |
| PP-OCRv6 W8A16 (PPQ) | 87,31% | 1,20% | 1.298.000 |
| **PP-OCRv6 W16A16 (PPQ)** | **24,75%** | **58,70%** | **2.380.544** |

O ONNX original, o preparado e o PPQ FP32 obtiveram as mesmas métricas. O exportador adaptou o grafo específico do OCR (GELU, BatchNorm antes de Squeeze e retirada do Softmax final). W16A16 preservou o acerto exato do FP32. W8A16 recuperou só 12 acertos em 1.000 exemplos frente ao W8A8.

Na placa, o reconhecedor usa BGR INT16 `[1,48,320,3]` com expoente −14 e saída `[1,40,6906]` com expoente −8. O recorte `tudo` teve a mesma transcrição no simulador e na placa. A integração manteve o detector YuNet-N INT8 em TFLite Micro.

- **Três imagens e 87 recortes fixos** — 939,9 ms por recorte em `SINGLE_CORE`, 818,9 ms em `AUTO` e 813,2 ms em `MULTI_CORE`.
- **Oito imagens com letterbox** — 226 caixas, média de 815,0 ms por recorte em `MULTI_CORE`, incluindo preparo e CTC. A placa reportou 2.530.560 bytes de PSRAM livre ao final de cada requisição.
- **Limites** — os tempos são médias observadas, sem p95. A avaliação de 1.000 palavras foi feita no PC. A qualidade de ponta a ponta depende também da detecção.

Para reproduzir no OCR-Wolosky, consulte o [experimento de exportação](../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/README.md), o [script de avaliação](../experimentos_esp_dl/PP-OCRv6_tiny_rec_onnx/evaluate_recognition.py) e o [firmware v5](../firmware/esp32-s3-code-v5_ppocrv6/README.md). Esses arquivos são específicos do OCR. O classificador das seções 3 a 5 pode ser adaptado sem eles.

### Indra Tiny W16A16 no ESP32-S3

O [experimento Indra](../experimentos_esp_dl/indra_tiny/README.md) passou na validação FP32 e na simulação W16A16. A [v7](../firmware/esp32-s3-code-v7_indra_ocr/README.md) ainda precisou de ajustes no ESP-DL 3.3.18. Ao portar outro modelo, verifique estes pontos.

- **Operadores.** Confira tipo, layout, eixos e grupos no `.info`. O REC exigiu decompor convoluções de 14 grupos. O DET exigiu implementar localmente três Resize INT16 por vizinho mais próximo.
- **Paridade.** Compare tensores intermediários e a decisão final com entradas idênticas. Aplicar explicitamente a máscara do REC reduziu as divergências de argmax de 24 para zero em 62 passos, mesmo com diferenças de uma unidade INT16 nos logits.
- **Memória.** Meça o maior bloco contínuo com a rede ativa. Na v7, havia 357.696 B livres de PSRAM, mas o maior bloco tinha 241.664 B para uma imagem de 262.144 B. A reutilização de tensores inativos depende de arenas separadas e execução serial.

## 9. Checklist de entrega

- [ ] Limites de qualidade, latência, energia e memória definidos para a placa real.
- [ ] Modelo piloto exportado, carregado e executado antes do treino longo.
- [ ] Pré-processamento, classes, unidades e pós-processamento registrados e versionados.
- [ ] Framework e ONNX FP32 comparados com as mesmas entradas.
- [ ] Calibração representativa, validação independente e teste final separado.
- [ ] Variantes avaliadas na métrica da tarefa, com sementes e versões registradas.
- [ ] Alvo `esp32s3`, dimensões, dtype, layout e expoentes conferidos no binário escolhido.
- [ ] Vetor conhecido validado na placa e inferência conferida com o sensor real.
- [ ] Latência, picos de memória e estabilidade verificados sob carga em execuções repetidas.
- [ ] Artefato de produção reproduzível, com identificador do modelo, dependências, configuração do firmware e resultados.
