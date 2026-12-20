"""Dedicated Keras OCR worker subprocess (isolated Python GIL + CUDA context)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any, Optional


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


def worker_main(
    conn: Any,
    model_path: str,
    vocab_path: str,
    keras_home: str,
    default_use_tta: bool,
) -> None:
    os.environ["KERAS_BACKEND"] = "torch"
    os.environ["KERAS_HOME"] = keras_home

    root = str(Path(__file__).resolve().parent.parent)
    if root not in sys.path:
        sys.path.insert(0, root)

    try:
        import numpy as np
        import torch
        import keras
        import model as _model_defs  # noqa: F401  registers custom Keras layers
        from augmentations import clean_photo_rgb, resize_pad_rgb
        from predict import beam_search_decode, make_tta_views

        device = "cuda" if torch.cuda.is_available() else "cpu"
        with open(vocab_path, "r", encoding="utf-8") as f:
            vocab = json.load(f)
        inst = keras.models.load_model(model_path, compile=False, safe_mode=True)

        # Warm up CUDA/cuDNN kernels once per worker subprocess
        n_views = 3 if default_use_tta else 1
        dummy_views = np.zeros((n_views, 128, 512, 3), dtype=np.float32)
        mem = inst.encode(dummy_views, training=False)
        bos_id = int(vocab.get("<BOS>", 2))
        dec = np.full((n_views, 1), bos_id, dtype=np.int32)
        _ = inst.decode(dec, mem, training=False)

        conn.send({"ready": True, "device": device})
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
            img_np = np.frombuffer(msg["rgb_bytes"], dtype=np.uint8).reshape((h, w, 3)).copy()
            if msg["clean_rgb"]:
                img_np = clean_photo_rgb(img_np)

            eff_max_hw = float(msg["max_hw_ratio"])
            hw_ratio = img_np.shape[0] / max(img_np.shape[1], 1)
            if eff_max_hw > 0 and hw_ratio > eff_max_hw:
                conn.send({
                    "ok": True,
                    "result": {
                        "latex": "",
                        "confidence": 0.0,
                        "min_token_prob": 0.0,
                        "needs_fallback": True,
                        "fallback_reason": f"multiline_aspect({hw_ratio:.2f})",
                    },
                })
                continue

            final_u8 = resize_pad_rgb(img_np, target_h=128, target_w=512)
            views = make_tta_views(final_u8, use_tta=bool(msg["use_tta"]))
            latex, details = beam_search_decode(
                inst,
                views,
                vocab,
                beam_size=int(msg["beam_size"]),
                return_details=True,
            )

            fallback_reason: Optional[str] = None
            if not latex.strip():
                fallback_reason = "empty_output"
            elif details["has_unk"]:
                fallback_reason = "unk_token"
            elif not _has_balanced_braces(latex):
                fallback_reason = "unbalanced_braces"
            elif details["mean_prob"] < float(msg["min_mean_prob"]):
                fallback_reason = "low_mean_confidence"
            elif details["min_prob"] < float(msg["min_token_prob"]):
                fallback_reason = "low_min_confidence"

            conn.send({
                "ok": True,
                "result": {
                    "latex": latex,
                    "confidence": round(details["mean_prob"], 4),
                    "min_token_prob": round(details["min_prob"], 4),
                    "needs_fallback": fallback_reason is not None,
                    "fallback_reason": fallback_reason,
                },
            })
        except Exception as exc:
            conn.send({"ok": False, "error": str(exc)})
        finally:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
