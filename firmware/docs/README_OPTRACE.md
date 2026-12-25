# OPTRACE para TFLite Micro

O `OPTRACE` é uma instrumentação local que registra o conteúdo da saída de cada operador por meio de um hash FNV‑1a de 32 bits. Use-o para localizar o primeiro tensor que diverge entre o dispositivo e uma referência no PC. A implementação deste projeto fica em [micro_graph.cc](fast_cnn_cats_components/tflite-lib/tensorflow/lite/micro/micro_graph.cc) e o comparador fica em [trace_operadores_pc.py](gatos_cachorro_unet_v5_fast_scnn_96px/esp32_s3_code/python/trace_operadores_pc.py).

## 1. Instrumentar o firmware

1. Localize a cópia do TFLite Micro usada pelo build do outro projeto. Em `tensorflow/lite/micro/micro_graph.cc`, procure por `MicroGraph::InvokeSubgraph()` e `registration->invoke(context_, node)`. Se a revisão tiver outra estrutura, procure o ponto que invoca cada nó.
2. Copie de `micro_graph.cc` a função abaixo para o namespace anônimo. Reutilize `OpNameFromRegistration()` se já existir. Se precisar copiá-la, ajuste o tipo do parâmetro à versão da biblioteca. O exemplo usa `TfLiteEvalTensorByteLength()` de `tensorflow/lite/micro/memory_helpers.h` e `MicroPrintf()` de `tensorflow/lite/micro/micro_log.h`.

```cpp
uint32_t OpTraceFnv1a(const void* data, size_t size) {
  const auto* bytes = static_cast<const uint8_t*>(data);
  uint32_t hash = 2166136261u;
  for (size_t i = 0; i < size; ++i) {
    hash ^= bytes[i];
    hash *= 16777619u;
  }
  return hash;
}
```

3. Dentro do loop dos operadores, insira o bloco imediatamente após `registration->invoke()`, antes de `ResetTempAllocations()` e do próximo operador. Esse é o ponto em que os bytes ainda pertencem à saída registrada. A arena pode reutilizar o buffer durante o restante da inferência.

```cpp
if (invoke_status == kTfLiteOk && node->outputs != nullptr) {
  for (int index = 0; index < node->outputs->size; ++index) {
    const int tensor_idx = node->outputs->data[index];
    if (tensor_idx < 0) {
      continue;
    }
    const auto* output = &subgraph_allocations_[subgraph_idx].tensors[tensor_idx];
    size_t bytes = 0;
    if (output->data.raw == nullptr ||
        TfLiteEvalTensorByteLength(output, &bytes) != kTfLiteOk) {
      continue;
    }

    int min_value = 0;
    int max_value = 0;
    int32_t sum_value = 0;
    if (output->type == kTfLiteInt8 || output->type == kTfLiteUInt8) {
      for (size_t offset = 0; offset < bytes; ++offset) {
        const int value = output->type == kTfLiteInt8
                              ? output->data.int8[offset]
                              : output->data.uint8[offset];
        if (offset == 0 || value < min_value) min_value = value;
        if (offset == 0 || value > max_value) max_value = value;
        sum_value += value;
      }
    }

    MicroPrintf(
        "OPTRACE op=%d name=%s tensor=%d bytes=%d hash=%x min=%d max=%d sum=%d",
        static_cast<int>(i), OpNameFromRegistration(registration), tensor_idx,
        static_cast<int>(bytes),
        static_cast<unsigned>(OpTraceFnv1a(output->data.raw, bytes)), min_value,
        max_value, static_cast<int>(sum_value));
  }
}
```

O hash cobre os bytes brutos de qualquer tipo. O bloco calcula mínimo, máximo e soma somente para INT8/UINT8. Para outros tipos, compare o tamanho e o hash ou implemente as mesmas estatísticas nos dois lados. A soma de 32 bits é suficiente para os tensores deste experimento. Se o outro modelo usar tensores maiores, use uma soma de 64 bits com um especificador suportado pelo logger ou omita a soma e ajuste o parser.

## 2. Capturar uma execução comparável

1. Use o mesmo `.tflite` nos dois lados e confirme a igualdade byte a byte dos tensores de entrada já quantizados, ou compare seus hashes. Isso cobre resize, ordem de canais, normalização e quantização. Adapte `MODEL_PATH`, `INPUT_INFO_PATH`, tipo, shape e pré-processamento ao novo modelo. Para isolar o runtime, também é possível alimentar o PC com os bytes do tensor de entrada capturado no dispositivo.
2. Recompile e grave o firmware de diagnóstico. Em projetos PlatformIO, execute `pio device monitor | tee optrace_esp32.log`, dispare uma única inferência e encerre o monitor. Confirme que o serial registrou as linhas `OPTRACE` completas e que a inferência chegou ao último operador.
3. No PC, use o comparador como base. Ele usa LiteRT com `BUILTIN_REF` e `experimental_preserve_all_tensors=True`, obtém os tensores com `_get_ops_details()` e `get_tensor()` e calcula FNV‑1a sobre bytes contíguos. `_get_ops_details()` é uma API privada, sujeita a mudanças entre versões. Para grafos simples com tensores intermediários preservados, a leitura após `invoke()` permite comparar as saídas. Se houver controle de fluxo ou reescrita de tensores, capture as saídas por execução do nó também no runtime de referência.

Exemplo de comparação a partir de `esp32_s3_code/` neste projeto.

```bash
mkdir -p python/results_pc
INPUT_IMAGE_PATH="$PWD/python/imgs/golden_recortado.jpg" \
  python python/trace_operadores_pc.py optrace_esp32.log
```

## 3. Interpretar e confirmar

- Para um grafo simples, compare `(op, tensor)` e confira nome, tipo, shape e tamanho antes do hash. O script atual ignora chaves ausentes e agrega registros repetidos pela mesma chave. Confira a cobertura e use um log por inferência. Para subgrafos ou loops, inclua subgrafo e ocorrência na chave e adapte o parser.
- A primeira divergência indica onde a diferença apareceu. Inspecione as entradas do nó, os parâmetros de quantização, o padding, as shapes e o kernel. Diferenças de arredondamento podem alterar o hash mesmo com erro numérico pequeno. Compare os valores brutos do tensor suspeito para medir o erro e confirmar a causa.
- No Fast‑SCNN, a primeira diferença ocorreu no operador 46, `SPACE_TO_BATCH_ND`, tensor 141. Substituir apenas os bytes de padding da referência por `0xAA` reproduziu o hash incorreto `d0a7c58b`. Inicializar `output_offset` com o zero-point da saída restaurou o hash `e5f1a78b`. Os 61 hashes passaram a coincidir e os logits finais foram comparados byte a byte. [Relato do defeito](gatos_cachorro_unet_v5_fast_scnn_96px/esp32_s3_code/README_UPSTREAM_SPACE_TO_BATCH_ND.md)
- Após a correção, repita o teste com a mesma entrada e compare os logits finais. Desative o trace para medir latência, pois o hash e o log serial afetam o tempo de execução.
