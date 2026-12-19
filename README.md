# model-hme100k (Keras 3 Full-RGB Image-to-LaTeX)

Projeto autónomo em Keras 3 (backend PyTorch GPU) construído para **equações matemáticas manuscritas isoladas fotografadas em papel ou quadro branco**, treinado em **HME100K** a cores (full-RGB).

## Modelos e Arquitetura

Este repositório inclui **dois modelos OCR complementares** treinados em **HME100K** full-RGB, servidos em conjunto através de um **router dinâmico em 2 níveis** em `ocr_service/`:

### 1. Especialista Personalizado (`DenseNet121 + Transformer`, Keras 3 — `model.py`)
- **Backbone Visual RGB Pré-treinado:** `keras.applications.DenseNet121` (truncada em `conv3_block12_concat`) com entrada RGB `(128, 512, 3)` + `Conv2D(strides=(1, 2))` produzindo um mapa de características **`16 × 32`**.
- **Codificação Posicional 2D (`PositionalEncoding2D`):** Codificação sinusoidal 2D fixa (linha/coluna) registada como peso não treinável no Keras para colocação segura em GPU e serialização nativa em `.keras`.
- **Encoder Transformer (2 camadas) + Decoder (4 camadas):** Raciocínio visual global em 2D + geração autoregressiva causal de LaTeX sobre um vocabulário de **195 tokens**, descodificado com **TTA de 3 vistas (`0°, ±1.5°`)** e **beam search (`beam=6`)**.
- **Serialização nativa `.keras`:** Todas as camadas personalizadas, função de perda (`MaskedSparseCategoricalCrossentropy`) e métricas (`MaskedTokenAccuracy`, `TeacherForcedExactMatch`) estão registadas com `@keras.saving.register_keras_serializable`.
- **Perfil:** Checkpoint de ~102 MB, ~0.5 GB de VRAM por worker (suporta **4 workers paralelos**), inferência em **~310–380 ms**, **71.60% ExpRate** em 5.000 imagens de teste do HME100K. Vocabulário fechado de 195 tokens (ideal para matemática padrão / secundário).

### 2. VLM Afinado (`Qwen2.5-VL-3B-Instruct` + LoRA — `qwen_lora/`)
- **Arquitetura:** Modelo Vision-Language de 3B parâmetros afinado com **LoRA** em HME100K + `RealPhotoRGBAugmentor` (`min_pixels=128×256`, `max_pixels=128×512` no treino / `256×512` na inferência).
- **Perfil:** Resolução dinâmica e **vocabulário LaTeX aberto** (suporta matrizes, equações multi-linha e símbolos universitários como `\mathbb`, `\hbar`, `\tilde`, `\dagger`). Consome ~6.5 GB de VRAM (1 worker), inferência em **~1.6 s**, **69.64% ExpRate** em 5.000 imagens de teste do HME100K (alinhado com o Uni-MuMER publicado a 69.50%) e **70.1% de precisão média por token** em 31 fotos universitárias reais.

### 3. Router Dinâmico em 2 Níveis e Benchmarks (`ocr_service/main.py`)
Os pedidos chegam primeiro a **4 workers paralelos do Keras**; se o Keras devolver `<UNK>`, chavetas `{}` desequilibradas, saída vazia ou confiança baixa (`mean_prob < 0.82` ou `min_prob < 0.30`), o pedido é encaminhado automaticamente para o **Qwen2.5-VL-3B LoRA**.

| Modelo / Benchmark | Conjunto de Dados | ExpRate (Exato) | ≤ 1 erro | ≤ 2 erros | Precisão Média Token |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Keras DenseNet121 + Transformer** | 5.000 teste HME100K | **71.60%** | **86.36%** | **91.68%** | **96.27%** |
| **Qwen2.5-VL-3B + LoRA** | 5.000 teste HME100K | **69.64%** | **85.42%** | **90.92%** | **96.10%** |
| **API 2 Níveis em Produção (4× concorrente)** | 5.000 teste HME100K | **72.00%** *(95.9% Keras, 4.1% Qwen)* | **86.70%** | **91.92%** | **96.40%** *(3.07 req/s, 0 erros HTTP)* |
| **API 2 Níveis em Produção (4× concorrente)** | 50 fotos universitárias | **22.6%** *(24% Keras, 76% Qwen)* | — | — | **70.08%** *(0 erros HTTP)* |

#### Ablação de Inferência e Recursos (1 worker, 5.000 teste HME100K — RTX 5060 Ti)

Medições *end-to-end* através do serviço OCR (1 worker / 1 imagem de cada vez, 0 erros HTTP em 30.000 inferências):

| Configuração | ExpRate | ≤ 1 err | ≤ 2 err | TokAcc | Média (ms) | P50 (ms) | P95 (ms) | p/s | Fallback |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keras (`beam=1`, `TTA=off`) | 70.90% | 85.92% | 91.20% | 96.12% | 321.0 | 283.3 | 617.7 | 3.11 | 0.0% |
| Keras (`beam=6`, `TTA=off`) | 71.02% | 86.04% | 91.48% | 96.18% | 357.3 | 319.4 | 670.2 | 2.80 | 0.0% |
| Keras (`beam=6`, `TTA=on`) | 71.60% | 86.36% | 91.68% | 96.27% | 362.2 | 324.5 | 677.3 | 2.76 | 0.0% |
| Keras (`beam=16`, `TTA=off`) | 71.00% | 86.02% | 91.40% | 96.10% | 388.8 | 349.9 | 709.8 | 2.57 | 0.0% |
| Keras (`beam=16`, `TTA=on`) | 71.58% | 86.34% | 91.62% | 96.21% | 397.4 | 356.1 | 738.3 | 2.52 | 0.0% |
| Auto Keras+Qwen (`beam=6`, `TTA=on`) | **72.00%** | **86.70%** | **91.92%** | **96.40%** | 588.2 | 352.0 | 1982.6 | 1.70 | 4.1% |

> **Recursos de hardware** (amostra de **1.000 imagens** por configuração; 560–833 amostras/config; VRAM reflete o uso total da GPU reportado pelo driver):

| Configuração | VRAM Média (MB) | VRAM Pico (MB) | GPU Média (%) | GPU Pico (%) | RAM Pico (GB) | CPU Média (%) | Temp Pico (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Keras (`beam=1`, `TTA=off`) | 1465.4 | 1489.0 | 9.4 | 14.0 | 3.46 | 10.2 | 48.0 |
| Keras (`beam=6`, `TTA=off`) | 1490.5 | 1620.0 | 12.8 | 19.0 | 3.51 | 10.4 | 54.0 |
| Keras (`beam=6`, `TTA=on`) | 1938.1 | 3136.0 | 20.6 | 36.0 | 3.46 | 10.7 | 65.0 |
| Keras (`beam=16`, `TTA=off`) | 1619.6 | 2352.0 | 17.5 | 37.0 | 3.44 | 10.6 | 64.0 |
| Keras (`beam=16`, `TTA=on`) | 2288.5 | 14088.0 | 35.1 | 78.0 | 3.49 | 10.7 | 62.0 |
| Auto Keras+Qwen (`beam=6`, `TTA=on`) | 9410.5 | 10280.0 | 25.1 | 61.0 | 5.31 | 10.7 | 62.0 |

## Dados e Aumentações (`prepare_hme100k.py`, `augmentations.py`)
- **Divisão disjunta em 3 partes (`data/hme100k/`):**
  - `train` (91.109 amostras): Usado para treino e construção de `checkpoints/vocabulary.json` (sem fuga de dados).
  - `valid` (3.000 amostras): Usado para seleção do `best.keras`, `ReduceLROnPlateau` e *early stopping*.
  - `test` (5.000 amostras): Mantido totalmente isolado durante o treino.
- **Aumentações Full-RGB de Papel + Quadro Branco (`RealPhotoRGBAugmentor`):** Inclinação geométrica/perspetiva, gradientes de iluminação, sombras suaves e reflexos especulares de quadro branco, variação de temperatura de cor e marcadores HSV, desfocagem/ruído/compressão JPEG de câmara, e 50% de alinhamento com `clean_photo_rgb`.
- **Limpeza com Preservação de Cor (`clean_photo_rgb`):** Nivela iluminação irregular por canal RGB sem apagar traços horizontais de `\frac`/`\sqrt`, e recorta automaticamente pela intensidade mínima dos canais (preservando marcadores coloridos de quadro branco).

## Ficheiros
- `prepare_hme100k.py` — Descarrega o HME100K do Hugging Face, cria `checkpoints/vocabulary.json` e guarda os *shards* RGB comprimidos
- `model.py` — Modelo RGB `HME100KModel` em Keras 3, função de perda e métricas personalizadas
- `augmentations.py` — `RealPhotoRGBAugmentor`, `clean_photo_rgb` e `resize_pad_rgb`
- `logging_utils.py` — Registo automático em `output.txt`
- `train.py` — Pipeline de treino `model.fit()` em Keras com *warmup* de LR e diagnóstico de `<UNK>`
- `predict.py` — Inferência com *beam search* e confiança por token (`--image`, `--image-dir` ou `--eval-test`) + `review_dashboard.html`
- `parse_logs.py` — Painel interativo de curvas de treino
- `qwen_lora/` — Scripts de treino LoRA (`train_qwen_lora.py`) e avaliação (`eval_qwen.py`) do Qwen2.5-VL-3B
- `ocr_service/` — Serviço FastAPI em GPU (`main.py`, `Dockerfile`) para Keras paralelo e Qwen fallback

## Comandos

### 1. Descarregar e Preparar Shards Full-RGB do HME100K
```powershell
python prepare_hme100k.py
```

### 2. Treinar
```powershell
python train.py --fresh
```
Retomar treino:
```powershell
python train.py --resume
```

### 3. Avaliar / Prever
Foto única:
```powershell
python predict.py --image caminho\para\equacao.jpg
```
Pasta de fotos (`test_photos/` -> `review_dashboard.html`):
```powershell
python predict.py --image-dir test_photos
```
Conjunto de teste HME100K (5.000 imagens com `--max-samples 0`):
```powershell
python predict.py --eval-test --max-samples 0
```

### 4. Gerar gráficos dos logs de treino (`output.txt`)
```powershell
python parse_logs.py
```
