"""Dedicated Qwen2.5-VL LoRA OCR worker subprocess (full VRAM release on unload)."""

from __future__ import annotations

import os
from pathlib import Path
import sys
from typing import Any, Optional


def worker_main(
    conn: Any,
    model_id: str,
    adapter_path: str,
    hf_home: str,
    min_pixels: int,
    max_pixels: int,
) -> None:
    os.environ["HF_HOME"] = hf_home
    Path(hf_home).mkdir(parents=True, exist_ok=True)

    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    try:
        import numpy as np
        from PIL import Image
        import torch
        from peft import PeftModel
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        from augmentations import clean_photo_rgb
        from qwen_lora.eval_qwen import predict_one

        has_cuda = torch.cuda.is_available()
        device = "cuda" if has_cuda else "cpu"
        dtype = torch.bfloat16 if has_cuda else torch.float32

        processor = AutoProcessor.from_pretrained(
            model_id,
            min_pixels=int(min_pixels),
            max_pixels=int(max_pixels),
        )
        base_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id,
            dtype=dtype,
            device_map="auto" if has_cuda else None,
            use_kernels=False,
        )

        adapter: Optional[str] = None
        adapter_dir = Path(adapter_path)
        if adapter_dir.is_dir() and (adapter_dir / "adapter_config.json").is_file():
            model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            adapter = str(adapter_dir)
        else:
            model = base_model

        model.eval()
        conn.send({"ready": True, "device": device, "adapter": adapter})
    except Exception as exc:
        try:
            conn.send({"ready": False, "error": str(exc)})
        except Exception:
            pass
        return

    while True:
        try:
            msg = conn.recv()
        except EOFError:
            break
        if msg is None or msg.get("cmd") == "shutdown":
            break
        if msg.get("cmd") != "predict":
            conn.send({"ok": False, "error": f"Unknown command: {msg.get('cmd')}"})
            continue

        try:
            w = int(msg["width"])
            h = int(msg["height"])
            img = Image.frombytes("RGB", (w, h), msg["rgb_bytes"])
            if msg["clean_rgb"]:
                cleaned = clean_photo_rgb(np.asarray(img, dtype=np.uint8))
                img = Image.fromarray(cleaned)

            latex = predict_one(
                model,
                processor,
                img,
                max_new_tokens=int(msg["max_new_tokens"]),
                repetition_penalty=float(msg["repetition_penalty"]),
                num_beams=int(msg["num_beams"]),
            )
            conn.send({
                "ok": True,
                "result": {
                    "latex": latex,
                    "confidence": None,
                    "min_token_prob": None,
                    "needs_fallback": False,
                    "fallback_reason": None,
                },
            })
        except Exception as exc:
            conn.send({"ok": False, "error": str(exc)})
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
