"""FastAPI GPU inference service for handwritten math OCR (Qwen2.5-VL LoRA or Keras)."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
import io
import json
import os
from pathlib import Path
import sys
import time
from typing import Any, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
import numpy as np
from PIL import Image, ImageOps

OCR_DIR = Path(__file__).resolve().parent
ROOT = OCR_DIR.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class BaseOcrBackend:
    name: str = "base"
    device: str = "cpu"
    adapter: Optional[str] = None

    def load(self) -> None:
        raise NotImplementedError

    def predict(self, pil_img: Image.Image) -> str:
        raise NotImplementedError


class QwenOcrBackend(BaseOcrBackend):
    name = "qwen"

    def __init__(self) -> None:
        self.model_id = os.getenv("QWEN_MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
        self.adapter_path = os.getenv(
            "QWEN_ADAPTER_PATH",
            str(ROOT / "qwen_lora" / "checkpoints" / "best_lora"),
        )
        self.hf_home = os.getenv("HF_HOME", str(ROOT / "data" / "hf_cache"))
        self.clean_rgb = _env_bool("OCR_CLEAN_RGB", False)
        self.max_new_tokens = int(os.getenv("OCR_MAX_NEW_TOKENS", "192"))
        self.model: Any = None
        self.processor: Any = None

    def load(self) -> None:
        Path(self.hf_home).mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", self.hf_home)

        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        has_cuda = torch.cuda.is_available()
        self.device = "cuda" if has_cuda else "cpu"
        dtype = torch.bfloat16 if has_cuda else torch.float32

        self.processor = AutoProcessor.from_pretrained(
            self.model_id,
            min_pixels=256 * 28 * 28,
            max_pixels=768 * 28 * 28,
        )
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            self.model_id,
            dtype=dtype,
            device_map="auto" if has_cuda else None,
            use_kernels=False,
        )

        adapter_dir = Path(self.adapter_path)
        if adapter_dir.is_dir() and (adapter_dir / "adapter_config.json").is_file():
            self.model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            self.adapter = str(adapter_dir)
        else:
            self.model = base_model
            self.adapter = None

        self.model.eval()

    def predict(self, pil_img: Image.Image) -> str:
        from augmentations import clean_photo_rgb
        from qwen_lora.eval_qwen import predict_one

        img = pil_img
        if self.clean_rgb:
            cleaned = clean_photo_rgb(np.asarray(img, dtype=np.uint8))
            img = Image.fromarray(cleaned)
        return predict_one(self.model, self.processor, img, max_new_tokens=self.max_new_tokens)


class KerasOcrBackend(BaseOcrBackend):
    name = "keras"

    def __init__(self) -> None:
        self.model_path = os.getenv(
            "KERAS_MODEL_PATH",
            str(ROOT / "checkpoints" / "best.keras"),
        )
        self.vocab_path = os.getenv(
            "KERAS_VOCAB_PATH",
            str(ROOT / "checkpoints" / "vocabulary.json"),
        )
        self.keras_home = os.getenv("KERAS_HOME", str(ROOT / ".keras_home"))
        self.clean_rgb = _env_bool("OCR_CLEAN_RGB", True)
        self.beam_size = int(os.getenv("KERAS_BEAM_SIZE", "6"))
        self.use_tta = _env_bool("KERAS_USE_TTA", True)
        self.model: Any = None
        self.vocab: dict[str, int] = {}

    def load(self) -> None:
        os.environ.setdefault("KERAS_BACKEND", "torch")
        os.environ.setdefault("KERAS_HOME", self.keras_home)

        import torch
        import keras
        import model as _model_defs  # noqa: F401  registers custom Keras layers

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        with open(self.vocab_path, "r", encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.model = keras.models.load_model(self.model_path, compile=False)
        self.adapter = self.model_path

    def predict(self, pil_img: Image.Image) -> str:
        from augmentations import clean_photo_rgb, resize_pad_rgb
        from predict import beam_search_decode, make_tta_views

        img_np = np.asarray(pil_img, dtype=np.uint8)
        if self.clean_rgb:
            img_np = clean_photo_rgb(img_np)
        final_u8 = resize_pad_rgb(img_np, target_h=128, target_w=512)
        views = make_tta_views(final_u8, use_tta=self.use_tta)
        return beam_search_decode(
            self.model,
            views,
            self.vocab,
            beam_size=self.beam_size,
        )


def _create_backend(name: str) -> BaseOcrBackend:
    normalized = name.strip().lower()
    if normalized == "qwen":
        return QwenOcrBackend()
    if normalized == "keras":
        return KerasOcrBackend()
    raise ValueError(f"Unsupported OCR_BACKEND '{name}'. Expected 'qwen' or 'keras'.")


_backend: Optional[BaseOcrBackend] = None
_infer_lock = asyncio.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _backend
    backend_name = os.getenv("OCR_BACKEND", "qwen")
    backend = _create_backend(backend_name)
    if not _env_bool("OCR_SKIP_MODEL_LOAD", False):
        backend.load()
    _backend = backend
    yield
    _backend = None


app = FastAPI(
    title="HME100K Math OCR Model Service",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict[str, Any]:
    if _backend is None:
        return {
            "status": "initializing",
            "backend": os.getenv("OCR_BACKEND", "qwen"),
            "model_loaded": False,
            "device": "unknown",
            "adapter": None,
        }
    loaded = getattr(_backend, "model", None) is not None
    return {
        "status": "ok" if loaded else "not_loaded",
        "backend": _backend.name,
        "model_loaded": loaded,
        "device": _backend.device,
        "adapter": _backend.adapter,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> dict[str, Any]:
    if _backend is None or getattr(_backend, "model", None) is None:
        raise HTTPException(status_code=503, detail="OCR model is not loaded.")

    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty image upload.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 10 MB limit.")

    try:
        with Image.open(io.BytesIO(raw)) as img:
            pil_img = ImageOps.exif_transpose(img).convert("RGB")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {exc}") from exc

    t0 = time.perf_counter()
    async with _infer_lock:
        latex = await asyncio.to_thread(_backend.predict, pil_img)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "latex": latex,
        "backend": _backend.name,
        "latency_ms": round(elapsed_ms, 1),
    }
