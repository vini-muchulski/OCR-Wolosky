# Guia Universal de Otimização: Batch Size, Steps e Velocidade de Treinamento

Guia prático e reutilizável para **qualquer projeto de Deep Learning** — **Transformers/LLMs, CNNs (classificação, detecção, segmentação 2D/3D), Vision Transformers (ViT) e *fine-tuning*** (full ou LoRA) — explicando como escolher **`BATCH_SIZE`**, **orçamento de `STEPS`**, **precisão numérica** e **pipeline de dados** para extrair o máximo de cada GPU sem prejudicar a convergência.

---

## 1. Fundamentos: Por que *Steps* importam mais que *Épocas*

Em um dataset com $N$ amostras e tamanho de lote efetivo $B_{\text{eff}}$:

- **Steps por época:** $\text{steps/época} = \left\lfloor \frac{N}{B_{\text{eff}}} \right\rfloor$ (com `drop_remainder=True`).
- **Atualizações totais de pesos:** $\text{total\_steps} = \text{épocas} \times \text{steps/época}$.
- **Batch efetivo com acumulação de gradiente:** $B_{\text{eff}} = B_{\text{micro}} \times K_{\text{accum}} \times N_{\text{GPUs}}$.

### Três regras que valem para qualquer arquitetura
1. **Quem ajusta os pesos são os *steps*, não as épocas.** Multiplicar $B_{\text{eff}}$ por $8\times$ reduz em $8\times$ o número de atualizações por época. Sem compensar com mais épocas (ou mais `MAX_STEPS`) e ajuste de Learning Rate, o modelo converge **pior**, mesmo vendo o dataset o mesmo número de vezes.
2. ***Critical Batch Size* ($B_{\text{crit}}$):** acima de certo $B_{\text{eff}}$ (que varia conforme tarefa, arquitetura e fase do treino), o gradiente já tem baixa variância. Dobrar o batch além de $B_{\text{crit}}$ traz retorno decrescente e tende a causar o ***large-batch generalization gap*** (mínimos mais agudos que generalizam pior na validação/teste).
3. **Prefira orçamento por *Steps* (`MAX_STEPS`):** em datasets grandes ou ao comparar runs com $B_{\text{eff}}$ diferentes, fixar `MAX_STEPS` e `EVAL_EVERY_STEPS` (com `dataset.repeat()`) garante comparação justa e controle exato do *learning rate schedule*.

---

## 2. Playbook em 5 Passos para Achar a Configuração Ideal

### Passo 1 — Acelere o hardware *antes* de inflar o `BATCH_SIZE`
Antes de subir o batch para "encher a GPU", elimine os gargalos de precisão, compilação e entrada de dados:

- **Precisão mista (`BF16` vs. `FP16`):**
  - **`bfloat16` (preferencial em RTX 30xx / 40xx / 50xx e H100):** tem o mesmo range dinâmico do FP32, **não precisa de *Loss Scaling*** e evita *overflow/NaN* em `Softmax`, `LayerNorm` e `BatchNorm`.
  - **`float16` (GPUs mais antigas como RTX 20xx / T4 / V100):** exige `GradScaler` / *Loss Scaling* automático.
  - **Regra universal:** mantenha a **função de perda (`loss`)** e os **pesos mestres do otimizador** em `float32`.
- **Compilação de grafo e layout de memória:**
  - **PyTorch:** `torch.compile(model)` + `torch.backends.cuda.matmul.allow_tf32 = True` + `torch.backends.cudnn.benchmark = True` (para CNNs com resolução fixa) + `memory_format=torch.channels_last` (NHWC acelera Tensor Cores em CNNs).
  - **TensorFlow/Keras:** `jit_compile=True` (XLA) + `drop_remainder=True` no treino (evita recompilações no último batch menor).
- **Pipeline de dados sem gargalo de CPU (especialmente crítico em CNNs!):**
  - Em visão computacional, decodificação de JPEG/PNG e *data augmentation* na CPU frequentemente travam a GPU. Use `DataLoader(..., num_workers=4..8, pin_memory=True, persistent_workers=True)` (PyTorch) ou `.prefetch(tf.data.AUTOTUNE)` + `num_parallel_calls=tf.data.AUTOTUNE` (TF).
  - *Sinal clássico de gargalo de CPU:* `GPU-Util` no `nvidia-smi` fica "serrilhando" (`0% → 95% → 0% → 95%`). Nesse caso, aumentar `BATCH_SIZE` **não resolve** — otimize a leitura/augmentation primeiro.

### Passo 2 — Faça um *Batch Sweep* curto para achar o "joelho" da GPU
Com `BF16` + compilação ativos, rode **~50–100 steps** testando potências de 2 (`B = 8, 16, 32, 64, 128, 256`) e meça:
1. **Throughput real:** `amostras/s`, `imagens/s` ou `tokens/s`.
2. **Potência real (`Pwr: Usage/Cap`) no `nvidia-smi`:** `GPU-Util = 100%` engana (indica apenas que há algum kernel ativo). Se uma RTX 3090 está em `150W / 350W` ou uma H100 em `180W / 700W`, os Tensor Cores ainda estão ociosos.

**Critério de parada:** escolha o **menor `BATCH_SIZE`** onde o ganho de throughput começa a achatar:
- Dobrar $B$ aumentou throughput em **`+60%–90%`** → a GPU estava ociosa, vale subir $B$.
- Dobrar $B$ aumentou throughput em **`< 15%`** → você atingiu o joelho da GPU; **pare aqui** para preservar mais *steps* e melhor generalização.

### Passo 3 — Falta VRAM? Use *Gradient Accumulation* e *Checkpointing*
Se o batch efetivo desejado ($B_{\text{eff}}$) não cabe na VRAM:
1. **Gradient Accumulation:** use o maior $B_{\text{micro}}$ que caiba com folga e acumule $K_{\text{accum}}$ passos antes de atualizar os pesos ($B_{\text{eff}} = B_{\text{micro}} \times K_{\text{accum}}$).
2. **Activation / Gradient Checkpointing:** descarta ativações intermediárias no *forward* e as recomputa no *backward* — economiza **40%–70% de VRAM** ao custo de apenas ~20%–30% de tempo.

> **⚠️ Armadilha clássica em CNNs com `BatchNorm`:**
> Diferente de `LayerNorm` / `RMSNorm` (Transformers), o **`BatchNorm` calcula média e variância sobre o *micro-batch* ($B_{\text{micro}}$)**, e **não** sobre $B_{\text{eff}}$.
> - Se $B_{\text{micro}} < 8$ (muito comum em segmentação 2D/3D de alta resolução ou detecção), o `BatchNorm` fica ruidoso e derruba a acurácia.
> - **Soluções:** trocar `BatchNorm` por **`GroupNorm`** (ou `InstanceNorm`, como na nnU-Net), usar `SyncBatchNorm` em multi-GPU, ou **congelar as camadas de `BatchNorm`** (`eval()`) durante *fine-tuning*.

### Passo 4 — Escale o Learning Rate e o Warmup ao mudar $B_{\text{eff}}$
Ao multiplicar $B_{\text{eff}}$ por um fator $k$:

| Otimizador | Uso típico | Regra de escala do LR | Warmup recomendado |
| :--- | :--- | :--- | :--- |
| **SGD + Momentum** | CNNs clássicas (ResNet, YOLO, nnU-Net) | **Linear:** $\text{LR}_{\text{novo}} \approx k \cdot \text{LR}_{\text{base}}$ | 3–5% dos steps (ou 1–5 épocas) |
| **Adam / AdamW** | Transformers, ViT, ConvNeXt, Fine-tuning | **Raiz quadrada:** $\text{LR}_{\text{novo}} \approx \sqrt{k} \cdot \text{LR}_{\text{base}}$ | 1–5% dos steps + **Cosine Decay** |

- **Atenção ao Noam Schedule (Transformers clássicos):** o pico de LR cai quando `WARMUP_STEPS` aumenta ($\text{LR}_{\max} \propto d_{\text{model}}^{-0.5} \cdot \text{warmup}^{-0.5}$). Em geral, `AdamW` + **Warmup linear + Cosine Decay** é mais previsível e fácil de calibrar.

### Passo 5 — Treino do Zero vs. *Fine-Tuning*
- **Treino do zero:** precisa de **muitos *steps*** e batch grande o suficiente para estabilizar os gradientes iniciais (ex.: `B_eff = 64–256` em visão/NLP).
- ***Fine-Tuning* (CNN pré-treinada, ViT, LLM/LoRA):**
  - O dataset costuma ser menor e os pesos já começam perto de um bom mínimo.
  - Use **`B_eff` menor** (ex.: `8–32` em visão, `16–64` em NLP) para garantir *steps* suficientes sem sobreajustar em poucas atualizações.
  - Use **LR 10×–100× menor** que no pré-treino (ex.: `1e-4` a `3e-4` para cabeça nova / LoRA; `1e-5` a `5e-5` para *backbone* descongelado).
  - Em CNNs pré-treinadas, considere **LR discriminativo** (LR menor nas camadas iniciais, maior na cabeça) ou *warmup* com backbone congelado nas primeiras épocas.

---

## 3. Onde vai a VRAM? (Diagnóstico rápido por tarefa)

Saber o que domina a memória evita perder tempo mexendo no parâmetro errado:

| Tarefa / Arquitetura | Principal consumidor de VRAM | Como aliviar sem destruir a qualidade |
| :--- | :--- | :--- |
| **CNN Classificação (`224–384px`)** | Mapas de ativação `[B, C, H, W]` | `BF16` + `channels_last` + *grad accum* (respeitando $B_{\text{micro}} \ge 16$ se usar `BatchNorm`). |
| **CNN Detecção / Segmentação (`512–1024px` / 3D)** | Ativações espaciais (crescem $O(H \cdot W)$ ou $O(D \cdot H \cdot W)$) | *Patch/crop* menor, *activation checkpointing*, **`GroupNorm`/`InstanceNorm`** em vez de `BatchNorm`. |
| **Transformers / NLP / ViT** | Atenção $O(B \cdot H \cdot L^2)$ e logits `[B, L, V]` | `BF16` + **FlashAttention / SDPA** + reduzir $L$ para o necessário + *grad accum*. |
| **Fine-tuning LoRA / QLoRA (LLMs)** | Pesos do modelo base + ativações de contexto longo | Quantizar base em 4-bit (QLoRA) + *gradient checkpointing* + `paged_adamw_8bit`. |

---

## 4. Guia Prático por GPU

### Comparativo de Hardware

| GPU | Arquitetura (CC) | VRAM | Banda de Memória | BF16 Tensor Cores | Observações Práticas |
| :--- | :--- | ---: | ---: | :---: | :--- |
| **RTX 3060 12GB** | Ampere (`8.6`) | 12 GB | ~360 GB/s | Sim | Ótima VRAM pelo preço; gargalo principal é banda/compute em resoluções ou contextos altos. |
| **RTX 5060 Ti 16GB** | Blackwell (`12.0`) | 16 GB | ~448 GB/s | Sim (+ FP8/FP4) | **Requer CUDA 12.8+** (PyTorch 2.7+ / builds recentes com suporte Blackwell). 16 GB dá folga real vs. 12 GB. |
| **RTX 3090 24GB** | Ampere (`8.6`) | 24 GB | ~936 GB/s | Sim | Banda 2,6× maior que a 3060; excelente para CNNs pesadas, segmentação e Transformers médios. |
| **H100 80GB HBM3** | Hopper (`9.0`) | 80 GB | ~3.350 GB/s | Sim (+ FP8) | Banda 3,6× maior que a 3090; **exige `BF16` + compilação + batch maior** para não ficar ociosa. |

---

### Pontos de Partida Recomendados (`BF16` + `torch.compile` / XLA)

> Valores pensados como **ponto inicial seguro** para o *batch sweep* (Passo 2). Ajuste $B_{\text{micro}}$ para cima/baixo conforme a resolução ou comprimento $L$ exato do seu projeto.

| Tarefa | RTX 3060 12GB | RTX 5060 Ti 16GB | RTX 3090 24GB | H100 80GB HBM3 |
| :--- | :--- | :--- | :--- | :--- |
| **CNN Classificação / FT** *(ResNet50, ConvNeXt, `224–384px`)* | `B=32–64` (`acc=1–2`) | `B=64–128` (`acc=1`) | `B=128–256` (`acc=1`) | `B=256–512` (`acc=1`)* |
| **CNN Segmentação / Detecção** *(U-Net, YOLO, `512–1024px`)* | `B=4–8` (`acc=2–4`) † | `B=8–16` (`acc=1–2`) | `B=16–32` (`acc=1–2`) | `B=32–64` (`acc=1`) |
| **Transformer / ViT Pequeno–Médio** *(`1M–30M` params, `L=512`)* | `B=16–32` (`acc=2–4`) | `B=32–64` (`acc=1–2`) | `B=64` (`acc=1–2`) | `B=64–256` (`acc=1`) |
| **Fine-Tuning LLM 7B–8B (QLoRA 4-bit)** *(`L=1024–2048`, ckpt)* | `B=1–2` (`acc=8–16`) | `B=2–4` (`acc=4–8`) | `B=4–8` (`acc=2–4`) | `B=16–32` (`acc=1–2`, LoRA BF16) |

*\*Em fine-tuning de datasets pequenos (<10k imagens), mesmo na H100, **não** use `B=512`: mantenha $B_{\text{eff}} \in [32, 128]$ para não ficar com poucos steps por época.*
*†Com `B_micro <= 8` em CNNs, prefira `GroupNorm`/`InstanceNorm` ou `BatchNorm` congelado.*

---

## 5. Exemplo Real: O Custo de Inflar o Batch sem Olhar os *Steps*

Resultados medidos com a **mesma arquitetura Transformer (958k params)** e o **mesmo dataset (200k pares, 21.990 no teste)**:

| Configuração | GPU / Precisão | Batch | Épocas | Steps Totais | Tempo / Época | Test Loss | Test Acc | Diagnóstico |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| Baseline local | RTX 3090 (FP32) | `8` | 5 | 124.500 | 475,0s | 0.9877 | 77,97% | Muitos steps, mas FP32 + `B=8` subutiliza a GPU. |
| Batch grande ingênuo | H100 (FP32) | `128` | 20 | **31.140** | 93,6s | **1.0140** | **76,53%** | **4× mais épocas, mas 4× menos steps → piorou!** |
| **Otimizado (Playbook)** | **H100 (BF16 + XLA)** | **`64`** | **40** | **121.368** | **46,7s** | **0.7957** | **81,45%** | **10,2× mais rápido + muitos steps → -19,4% na loss.** |

---

## 6. Checklist Universal Antes de Iniciar Qualquer Treino

- [ ] **Precisão:** `mixed_bfloat16` (Ampere/Hopper/Blackwell) ou `FP16 + GradScaler`, com `loss` em `float32`.
- [ ] **Compilação & Layout:** `torch.compile` / XLA `jit_compile=True`, `drop_remainder=True` no treino (e `channels_last` + `cudnn.benchmark` em CNNs).
- [ ] **DataLoader sem gargalo:** confirmar no `nvidia-smi` que a GPU não fica oscilando para 0% esperando CPU/disco.
- [ ] **Batch no joelho da GPU:** rodar ~100 steps testando potências de 2 medindo `amostras/s` + consumo em Watts (`W`), mantendo $B_{\text{eff}} \le B_{\text{crit}}$.
- [ ] **Normalização segura:** se $B_{\text{micro}} < 8$ em CNNs, evitar `BatchNorm` ativo (usar `GroupNorm`, `InstanceNorm` ou congelar BN no fine-tuning).
- [ ] **LR e Orçamento:** escalar LR ao mudar $B_{\text{eff}}$ ($\propto k$ no SGD, $\propto \sqrt{k}$ no Adam/AdamW) e controlar o treino por **`MAX_STEPS`** + **`EVAL_EVERY_STEPS`**.
