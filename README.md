# model-hme100k (Keras 3 Full-RGB Image-to-LaTeX)

Self-contained Keras 3 project (PyTorch GPU backend) built for **isolated handwritten math equations photographed from paper or a whiteboard**, trained from scratch on full-RGB **HME100K**.

## Architecture (`model.py`)
- **Pretrained RGB Vision Backbone:** `keras.applications.DenseNet121` (truncated at `conv3_block12_concat`) taking `(128, 512, 3)` RGB + `Conv2D(strides=(1, 2))` producing a **`16 × 32`** feature map.
- **2D Positional Encoding (`PositionalEncoding2D`):** Fixed 2D sinusoidal row/column encoding registered as a non-trainable Keras weight for safe GPU placement and `.keras` serialization.
- **Transformer Encoder (2 layers) + Decoder (4 layers):** Global 2D visual reasoning + causal autoregressive LaTeX generation.
- **Native `.keras` serialization:** All custom layers, loss (`MaskedSparseCategoricalCrossentropy`), and metrics (`MaskedTokenAccuracy`, `TeacherForcedExactMatch`) are registered with `@keras.saving.register_keras_serializable`.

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
