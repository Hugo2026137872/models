# model-hme100k (Keras 3 Full-RGB Image-to-LaTeX)

Modelos em Keras 3 (backend PyTorch GPU) e Qwen2.5-VL LoRA para reconhecimento de **equações matemáticas manuscritas fotografadas** em papel ou quadro branco, treinados em **HME100K** full-RGB.

## Modelos e Arquitetura

Servidos em conjunto via router dinâmico em 2 níveis em `ocr_service/`:

### 1. Especialista (`DenseNet121 + Transformer`, Keras 3 — `model.py`)
- **Arquitetura:** `DenseNet121` (até `conv3_block12_concat`, entrada `(128, 512, 3)`) + `Conv2D(strides=(1, 2))` → mapa `16 × 32`, `PositionalEncoding2D` fixa, Encoder Transformer (2 camadas) + Decoder (4 camadas), vocabulário fechado de **195 tokens**, **TTA 3 vistas (`0°, ±1.5°`)** e **beam search (`beam=6`)**.
- **Perfil:** ~102 MB (`.keras` nativo), **~1.94 GB VRAM média** (1 worker `beam=6, TTA=on`), **~362 ms**, **71.60% ExpRate** em 5.000 imagens HME100K. Corre num **pool elástico de subprocessos (`1–6` workers)** com descarga automática por inatividade (`ocr_service/keras_worker.py`).

### 2. VLM Afinado (`Qwen2.5-VL-3B-Instruct` + LoRA — `qwen_lora/`)
- **Arquitetura:** VLM 3B afinado com **LoRA** em HME100K + `RealPhotoRGBAugmentor` (`min_pixels=128×256`, `max_pixels=128×512` treino / `256×512` inferência).
- **Perfil:** Vocabulário LaTeX aberto (matrizes, equações multi-linha, `\mathbb`, `\hbar`, etc.), **~9.41 GB VRAM média** em modo `auto` Keras+Qwen, **~1.6 s**, **69.64% ExpRate** em HME100K e **70.1% precisão de tokens** em fotos universitárias reais. Corre em **subprocesso isolado (`ocr_service/qwen_worker.py`)** que liberta 100% da VRAM no `/unload`.

### 3. Router em 2 Níveis e Benchmarks (`ocr_service/main.py`)
Os pedidos entram no pool elástico Keras; se devolver `<UNK>`, chavetas `{}` desequilibradas, saída vazia ou baixa confiança (`mean_prob < 0.82` ou `min_prob < 0.30`), encaminha automaticamente para o Qwen. Ambos os workers chamam `torch.cuda.empty_cache()` após cada inferência.

| Modelo / Benchmark | Conjunto de Dados | ExpRate (Exato) | ≤ 1 erro | ≤ 2 erros | Precisão Média Token |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Keras DenseNet121 + Transformer** | 5.000 teste HME100K | **71.60%** | **86.36%** | **91.68%** | **96.27%** |
| **Qwen2.5-VL-3B + LoRA** | 5.000 teste HME100K | **69.64%** | **85.42%** | **90.92%** | **96.10%** |
| **API 2 Níveis (concorrente)** | 5.000 teste HME100K | **72.00%** *(95.9% Keras, 4.1% Qwen)* | **86.70%** | **91.92%** | **96.40%** *(3.07 req/s, 0 erros)* |
| **API 2 Níveis (concorrente)** | 50 fotos universitárias | **22.6%** *(24% Keras, 76% Qwen)* | — | — | **70.08%** *(0 erros)* |

#### Ablação de Inferência e Recursos (1 worker, 5.000 teste HME100K — RTX 5060 Ti)

Medições *end-to-end* (1 worker / 1 imagem de cada vez, 0 erros HTTP em 30.000 inferências):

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

## Dados e Aumentações
- **Splits (`data/hme100k/`):** `train` (91.109 — treino e `checkpoints/vocabulary.json`), `valid` (3.000 — seleção do `best.keras`), `test` (5.000 — isolado).
- **`RealPhotoRGBAugmentor` + `clean_photo_rgb`:** Inclinação/perspetiva, iluminação irregular, sombras/reflexos de quadro branco, variação HSV e ruído JPEG; nivelamento por canal RGB preservando traços horizontais e marcadores coloridos.

## Ficheiros
- `prepare_hme100k.py` — Download HME100K, vocabulário e shards RGB
- `model.py` / `augmentations.py` / `logging_utils.py` — Arquitetura Keras, aumentações e logs (`output.txt`)
- `train.py` / `predict.py` / `parse_logs.py` — Treino, inferência com *beam search*/dashboard e curvas
- `qwen_lora/` — Treino (`train_qwen_lora.py`) e avaliação (`eval_qwen.py`) do Qwen2.5-VL-3B
- `ocr_service/` — Serviço FastAPI GPU (`main.py`, `keras_worker.py`, `qwen_worker.py`, `Dockerfile`)

## Comandos

```powershell
# 1. Preparar dataset
python prepare_hme100k.py

# 2. Treinar (--fresh ou --resume)
python train.py --fresh

# 3. Avaliar (imagem única, pasta ou 5.000 teste HME100K)
python predict.py --image caminho\para\equacao.jpg
python predict.py --image-dir test_photos
python predict.py --eval-test --max-samples 0

# 4. Gráficos de treino
python parse_logs.py
```
