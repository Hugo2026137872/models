# model-hme100k (Keras 3 Full-RGB Image-to-LaTeX)

Self-contained Keras 3 project (PyTorch GPU backend) built for **isolated handwritten math equations photographed from paper or a whiteboard**, trained from scratch on full-RGB **HME100K**.

## Models & Architecture

This repository includes **two complementary OCR models** trained on full-RGB **HME100K**, served together via a **2-tier confidence router** in `ocr_service/`:

### 1. Custom Specialist (`DenseNet121 + Transformer`, Keras 3 — `model.py`)
- **Pretrained RGB Vision Backbone:** `keras.applications.DenseNet121` (truncated at `conv3_block12_concat`) taking `(128, 512, 3)` RGB + `Conv2D(strides=(1, 2))` producing a **`16 × 32`** feature map.
- **2D Positional Encoding (`PositionalEncoding2D`):** Fixed 2D sinusoidal row/column encoding registered as a non-trainable Keras weight for safe GPU placement and `.keras` serialization.
- **Transformer Encoder (2 layers) + Decoder (4 layers):** Global 2D visual reasoning + causal autoregressive LaTeX generation over a **195-token** vocabulary, decoded with **3-view TTA (`0°, ±1.5°`)** and **beam search (`beam=6`)**.
- **Native `.keras` serialization:** All custom layers, loss (`MaskedSparseCategoricalCrossentropy`), and metrics (`MaskedTokenAccuracy`, `TeacherForcedExactMatch`) are registered with `@keras.saving.register_keras_serializable`.
- **Profile:** ~102 MB checkpoint, ~0.5 GB VRAM per worker (supports **4 parallel workers**), **~310–380 ms** inference, **71.60% ExpRate** on 5,000 HME100K test images. Closed 195-token vocabulary (best for K-12 / standard single-line math).

### 2. Fine-Tuned VLM (`Qwen2.5-VL-3B-Instruct` + LoRA — `qwen_lora/`)
- **Architecture:** 3B-parameter Vision-Language Model fine-tuned with **LoRA** on HME100K + `RealPhotoRGBAugmentor` (`min_pixels=128×256`, `max_pixels=128×512` in training / `256×512` in inference).
- **Profile:** Dynamic resolution & **open LaTeX vocabulary** (handles matrices, multi-line layouts, and unseen university symbols like `\mathbb`, `\hbar`, `\tilde`, `\dagger`). Uses ~6.5 GB VRAM (1 worker), **~1.6 s** inference, **69.64% ExpRate** on 5,000 HME100K test images (matching published Uni-MuMER at 69.50%), and **70.1% mean token accuracy** on 31 real university photos.

### 3. 2-Tier Confidence Router & Benchmarks (`ocr_service/main.py`)
Incoming requests hit **4 parallel Keras workers** first; if Keras outputs `<UNK>`, unbalanced `{}` braces, empty LaTeX, or low token confidence (`mean_prob < 0.82` or `min_prob < 0.30`), the request automatically falls back to **Qwen2.5-VL-3B LoRA**.

| Model / Benchmark | Dataset | ExpRate (Exact) | ≤ 1 err | ≤ 2 err | Mean Token Acc |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Keras DenseNet121 + Transformer** | 5,000 HME100K test | **71.60%** | **86.36%** | **91.68%** | **96.27%** |
| **Qwen2.5-VL-3B + LoRA** | 5,000 HME100K test | **69.64%** | **85.42%** | **90.92%** | **96.10%** |
| **Live 2-Tier API (4× concurrent)** | 100 HME100K test | **66.0%** *(93% Keras, 7% Qwen)* | — | — | **91.57%** *(2.72 req/s, 0 errors)* |
| **Live 2-Tier API (4× concurrent)** | 50 University photos | **22.6%** *(24% Keras, 76% Qwen)* | — | — | **70.08%** *(0 errors)* |

## Data & Augmentations (`prepare_hme100k.py`, `augmentations.py`)
- **Disjoint 3-way split (`data/hme100k/`):**
  - `train` (~71.5k): Official HME100K `train` minus the validation slice — used for training and building `checkpoints/vocabulary.json` (no leakage).
  - `valid` (3,000 samples): Deterministically carved from official HME100K `train` — used for `best.keras` selection, `ReduceLROnPlateau`, and early stopping.
  - `test` (~24.6k): Official HME100K `test` — kept completely untouched during training.
- **Full-RGB Paper + Whiteboard Augmentations (`RealPhotoRGBAugmentor`):** Geometry/perspective tilt, illumination gradients, soft shadows & whiteboard specular glare, color-temperature & HSV marker jitter, camera blur/noise/JPEG, plus 50% alignment with `clean_photo_rgb`.
- **Color-Preserving Cleaning (`clean_photo_rgb`):** Flattens uneven lighting per RGB channel without erasing horizontal `\frac`/`\sqrt` bars, and auto-crops to ink using min-channel intensity (preserving colored whiteboard markers).

## Files
- `prepare_hme100k.py` — Downloads HME100K from Hugging Face, builds `checkpoints/vocabulary.json`, and writes compressed RGB shards
- `model.py` — Keras 3 RGB `HME100KModel`, custom loss, and metrics
- `augmentations.py` — `RealPhotoRGBAugmentor`, `clean_photo_rgb`, and `resize_pad_rgb`
- `logging_utils.py` — Automatic `output.txt` tee logger
- `train.py` — Keras `model.fit()` training pipeline with LR warmup and `<UNK>` diagnostics
- `predict.py` — Beam-search inference (single `--image`, `--image-dir`, or `--eval-test`) + `review_dashboard.html`
- `parse_logs.py` — Interactive hover-tooltip training dashboard

## Commands

### 1. Download & Prepare Full-RGB HME100K Shards
```powershell
python prepare_hme100k.py
```

### 2. Train
```powershell
python train.py --fresh
```
Resume training:
```powershell
python train.py --resume
```

### 3. Evaluate / Predict
Single photo:
```powershell
python predict.py --image path\to\equation.jpg
```
Folder of photos (`test_photos/` -> `review_dashboard.html`):
```powershell
python predict.py --image-dir test_photos
```
Held-out HME100K test split:
```powershell
python predict.py --eval-test --max-samples 500
```

### 4. Plot training logs (`output.txt`)
```powershell
python parse_logs.py
```
