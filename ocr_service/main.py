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

Image.MAX_IMAGE_PIXELS = int(os.getenv("OCR_MAX_IMAGE_PIXELS", "25000000"))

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


def _has_balanced_braces(latex: str) -> bool:
    depth = 0
    escaped = False
    for ch in latex:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


class BaseOcrBackend:
    name: str = "base"
    device: str = "cpu"
    adapter: Optional[str] = None

    def load(self) -> None:
        raise NotImplementedError

    def predict(self, pil_img: Image.Image) -> str:
        return self.predict_with_metadata(pil_img)["latex"]

    def predict_with_metadata(self, pil_img: Image.Image, **kwargs: Any) -> dict[str, Any]:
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
        self.max_new_tokens = int(os.getenv("OCR_MAX_NEW_TOKENS", "128"))
        self.repetition_penalty = float(os.getenv("QWEN_REPETITION_PENALTY", "1.05"))
        self.min_pixels = int(os.getenv("QWEN_MIN_PIXELS", str(128 * 256)))
        self.max_pixels = int(os.getenv("QWEN_MAX_PIXELS", str(256 * 512)))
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
            min_pixels=self.min_pixels,
            max_pixels=self.max_pixels,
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

    def predict_with_metadata(self, pil_img: Image.Image, **kwargs: Any) -> dict[str, Any]:
        from augmentations import clean_photo_rgb
        from qwen_lora.eval_qwen import predict_one

        img = pil_img
        if self.clean_rgb:
            cleaned = clean_photo_rgb(np.asarray(img, dtype=np.uint8))
            img = Image.fromarray(cleaned)
        latex = predict_one(
            self.model,
            self.processor,
            img,
            max_new_tokens=self.max_new_tokens,
            repetition_penalty=self.repetition_penalty,
        )
        return {
            "latex": latex,
            "confidence": None,
            "min_token_prob": None,
            "needs_fallback": False,
            "fallback_reason": None,
        }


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
        self.max_hw_ratio = float(os.getenv("KERAS_MAX_HW_RATIO", "0.0"))
        self.min_mean_prob = float(os.getenv("KERAS_FALLBACK_MEAN_PROB", "0.82"))
        self.min_token_prob = float(os.getenv("KERAS_FALLBACK_MIN_PROB", "0.30"))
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
        self.model = keras.models.load_model(self.model_path, compile=False, safe_mode=True)
        self.adapter = self.model_path

        # Warm up CUDA/cuDNN kernels once per worker at startup
        n_views = 3 if self.use_tta else 1
        dummy_views = np.zeros((n_views, 128, 512, 3), dtype=np.float32)
        mem = self.model.encode(dummy_views, training=False)
        bos_id = int(self.vocab.get("<BOS>", 2))
        dec = np.full((n_views, 1), bos_id, dtype=np.int32)
        _ = self.model.decode(dec, mem, training=False)

    def predict_with_metadata(
        self,
        pil_img: Image.Image,
        min_mean_prob: Optional[float] = None,
        min_token_prob: Optional[float] = None,
        max_hw_ratio: Optional[float] = None,
    ) -> dict[str, Any]:
        from augmentations import clean_photo_rgb, resize_pad_rgb
        from predict import beam_search_decode, make_tta_views

        eff_max_hw = self.max_hw_ratio if max_hw_ratio is None else float(max_hw_ratio)
        eff_min_mean = self.min_mean_prob if min_mean_prob is None else float(min_mean_prob)
        eff_min_tok = self.min_token_prob if min_token_prob is None else float(min_token_prob)

        img_np = np.asarray(pil_img, dtype=np.uint8)
        if self.clean_rgb:
            img_np = clean_photo_rgb(img_np)

        hw_ratio = img_np.shape[0] / max(img_np.shape[1], 1)
        if eff_max_hw > 0 and hw_ratio > eff_max_hw:
            return {
                "latex": "",
                "confidence": 0.0,
                "min_token_prob": 0.0,
                "needs_fallback": True,
                "fallback_reason": f"multiline_aspect({hw_ratio:.2f})",
            }

        final_u8 = resize_pad_rgb(img_np, target_h=128, target_w=512)
        views = make_tta_views(final_u8, use_tta=self.use_tta)
        latex, details = beam_search_decode(
            self.model,
            views,
            self.vocab,
            beam_size=self.beam_size,
            return_details=True,
        )

        fallback_reason: Optional[str] = None
        if not latex.strip():
            fallback_reason = "empty_output"
        elif details["has_unk"]:
            fallback_reason = "unk_token"
        elif not _has_balanced_braces(latex):
            fallback_reason = "unbalanced_braces"
        elif details["mean_prob"] < eff_min_mean:
            fallback_reason = "low_mean_confidence"
        elif details["min_prob"] < eff_min_tok:
            fallback_reason = "low_min_confidence"

        return {
            "latex": latex,
            "confidence": round(details["mean_prob"], 4),
            "min_token_prob": round(details["min_prob"], 4),
            "needs_fallback": fallback_reason is not None,
            "fallback_reason": fallback_reason,
        }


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
async def predict(
    file: UploadFile = File(...),
    min_mean_prob: Optional[float] = None,
    min_token_prob: Optional[float] = None,
    max_hw_ratio: Optional[float] = None,
) -> dict[str, Any]:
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
    except Image.DecompressionBombError as exc:
        raise HTTPException(status_code=400, detail="Image resolution exceeds safety limit.") from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid image file.") from exc

    t0 = time.perf_counter()
    async with _infer_lock:
        result = await asyncio.to_thread(
            _backend.predict_with_metadata,
            pil_img,
            min_mean_prob=min_mean_prob,
            min_token_prob=min_token_prob,
            max_hw_ratio=max_hw_ratio,
        )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "latex": result["latex"],
        "backend": _backend.name,
        "latency_ms": round(elapsed_ms, 1),
        "confidence": result["confidence"],
        "min_token_prob": result["min_token_prob"],
        "needs_fallback": result["needs_fallback"],
        "fallback_reason": result["fallback_reason"],
    }
