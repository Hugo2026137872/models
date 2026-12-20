"""FastAPI GPU inference service for handwritten math OCR (Qwen2.5-VL LoRA or Keras)."""

from __future__ import annotations

import asyncio
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import gc
import io
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Optional

from fastapi import Body, FastAPI, File, HTTPException, UploadFile
import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel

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

    def unload(self) -> None:
        self.model = None
        if hasattr(self, "processor"):
            self.processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_config(self) -> dict[str, Any]:
        return {}

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        return self.get_config()

    def pool_stats(self) -> Optional[dict[str, Any]]:
        return None

    def reap_idle_workers(self) -> int:
        return 0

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
        self.num_beams = int(os.getenv("QWEN_NUM_BEAMS", "1"))
        self.min_pixels = int(os.getenv("QWEN_MIN_PIXELS", str(128 * 256)))
        self.max_pixels = int(os.getenv("QWEN_MAX_PIXELS", str(256 * 512)))
        self.model: Any = None
        self.processor: Any = None
        self._ctx = multiprocessing.get_context("spawn")
        self._lock = threading.Lock()
        self._proc: Optional[multiprocessing.Process] = None
        self._conn: Any = None

    def get_config(self) -> dict[str, Any]:
        return {
            "clean_rgb": self.clean_rgb,
            "max_new_tokens": self.max_new_tokens,
            "repetition_penalty": self.repetition_penalty,
            "num_beams": self.num_beams,
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        if "clean_rgb" in updates:
            self.clean_rgb = bool(updates["clean_rgb"])
        if "max_new_tokens" in updates:
            self.max_new_tokens = max(16, min(int(updates["max_new_tokens"]), 512))
        if "repetition_penalty" in updates:
            self.repetition_penalty = max(1.0, min(float(updates["repetition_penalty"]), 2.0))
        if "num_beams" in updates:
            self.num_beams = max(1, min(int(updates["num_beams"]), 8))
        return self.get_config()

    def _stop_worker(self) -> None:
        conn = self._conn
        proc = self._proc
        self._conn = None
        self._proc = None
        self.model = None
        if conn is not None:
            try:
                conn.send({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.join(timeout=10.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5.0)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=3.0)
            except Exception:
                pass

    def load(self) -> None:
        from ocr_service.qwen_worker import worker_main

        with self._lock:
            if self._proc is not None and self._proc.is_alive() and self._conn is not None:
                self.model = self._proc
                return
            self._stop_worker()
            parent_conn, child_conn = self._ctx.Pipe(duplex=True)
            proc = self._ctx.Process(
                target=worker_main,
                args=(
                    child_conn,
                    self.model_id,
                    self.adapter_path,
                    self.hf_home,
                    self.min_pixels,
                    self.max_pixels,
                ),
                daemon=True,
            )
            proc.start()
            child_conn.close()
            try:
                if not parent_conn.poll(240.0):
                    raise RuntimeError("Timed out waiting for Qwen worker subprocess startup.")
                msg = parent_conn.recv()
                if not isinstance(msg, dict) or not msg.get("ready"):
                    err = msg.get("error", "Qwen worker failed to start.") if isinstance(msg, dict) else "Invalid Qwen worker handshake."
                    raise RuntimeError(err)
                self._conn = parent_conn
                self._proc = proc
                self.model = proc
                self.device = str(msg.get("device") or "cpu")
                self.adapter = msg.get("adapter")
            except Exception:
                try:
                    parent_conn.close()
                except Exception:
                    pass
                try:
                    if proc.is_alive():
                        proc.terminate()
                        proc.join(timeout=5.0)
                except Exception:
                    pass
                self._conn = None
                self._proc = None
                self.model = None
                raise

    def unload(self) -> None:
        with self._lock:
            self._stop_worker()
        gc.collect()

    def predict_with_metadata(self, pil_img: Image.Image, **kwargs: Any) -> dict[str, Any]:
        eff_clean_rgb = self.clean_rgb if kwargs.get("clean_rgb") is None else bool(kwargs["clean_rgb"])
        eff_max_tokens = (
            self.max_new_tokens
            if kwargs.get("max_new_tokens") is None
            else max(16, min(int(kwargs["max_new_tokens"]), 512))
        )
        eff_rep_pen = (
            self.repetition_penalty
            if kwargs.get("repetition_penalty") is None
            else max(1.0, min(float(kwargs["repetition_penalty"]), 2.0))
        )
        eff_num_beams = (
            self.num_beams
            if kwargs.get("num_beams") is None
            else max(1, min(int(kwargs["num_beams"]), 8))
        )

        rgb_img = pil_img.convert("RGB")
        w, h = rgb_img.size
        payload = {
            "cmd": "predict",
            "width": w,
            "height": h,
            "rgb_bytes": rgb_img.tobytes(),
            "clean_rgb": eff_clean_rgb,
            "max_new_tokens": eff_max_tokens,
            "repetition_penalty": eff_rep_pen,
            "num_beams": eff_num_beams,
        }

        with self._lock:
            if self._conn is None or self._proc is None or not self._proc.is_alive():
                raise RuntimeError("Qwen worker subprocess is not loaded.")
            try:
                self._conn.send(payload)
                if not self._conn.poll(180.0):
                    raise RuntimeError("Timed out waiting for Qwen worker prediction.")
                resp = self._conn.recv()
            except Exception as exc:
                self._stop_worker()
                raise RuntimeError(f"Qwen worker communication error: {exc}") from exc

        if not isinstance(resp, dict) or not resp.get("ok"):
            err = resp.get("error", "Qwen prediction failed.") if isinstance(resp, dict) else "Invalid Qwen worker response."
            raise RuntimeError(err)
        return dict(resp["result"])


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
        self.min_workers = max(1, min(int(os.getenv("KERAS_MIN_WORKERS", "1")), 6))
        self.max_workers = max(self.min_workers, min(int(os.getenv("KERAS_MAX_WORKERS", "4")), 6))
        self.idle_timeout_s = max(15, min(int(os.getenv("KERAS_IDLE_TIMEOUT_S", "120")), 3600))
        self._lifecycle_lock = threading.Lock()
        self._unloaded = False
        self._pool_lock = threading.Lock()
        self._pool_cond = threading.Condition(self._pool_lock)
        self._slots: list[dict[str, Any]] = []
        self._loading_count = 0
        self._next_slot_id = 1
        self.model: Any = None
        self.vocab: dict[str, int] = {}

    @staticmethod
    def _cleanup_cuda() -> None:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_config(self) -> dict[str, Any]:
        return {
            "clean_rgb": self.clean_rgb,
            "beam_size": self.beam_size,
            "use_tta": self.use_tta,
            "max_hw_ratio": self.max_hw_ratio,
            "min_mean_prob": self.min_mean_prob,
            "min_token_prob": self.min_token_prob,
            "min_workers": self.min_workers,
            "max_workers": self.max_workers,
            "idle_timeout_s": self.idle_timeout_s,
        }

    def update_config(self, updates: dict[str, Any]) -> dict[str, Any]:
        pool_changed = False
        if "clean_rgb" in updates:
            self.clean_rgb = bool(updates["clean_rgb"])
        if "beam_size" in updates:
            self.beam_size = max(1, min(int(updates["beam_size"]), 16))
        if "use_tta" in updates:
            self.use_tta = bool(updates["use_tta"])
        if "max_hw_ratio" in updates:
            self.max_hw_ratio = max(0.0, min(float(updates["max_hw_ratio"]), 5.0))
        if "min_mean_prob" in updates:
            self.min_mean_prob = max(0.0, min(float(updates["min_mean_prob"]), 1.0))
        if "min_token_prob" in updates:
            self.min_token_prob = max(0.0, min(float(updates["min_token_prob"]), 1.0))
        if "min_workers" in updates:
            self.min_workers = max(1, min(int(updates["min_workers"]), 6))
            pool_changed = True
        if "max_workers" in updates:
            self.max_workers = max(1, min(int(updates["max_workers"]), 6))
            pool_changed = True
        if self.max_workers < self.min_workers:
            self.max_workers = self.min_workers
        if "idle_timeout_s" in updates:
            self.idle_timeout_s = max(15, min(int(updates["idle_timeout_s"]), 3600))
        if pool_changed and self.vocab and self.model:
            self.apply_pool_limits()
        return self.get_config()

    def _spawn_worker(self) -> dict[str, Any]:
        from ocr_service.keras_worker import worker_main

        ctx = multiprocessing.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe(duplex=True)
        proc = ctx.Process(
            target=worker_main,
            args=(child_conn, self.model_path, self.vocab_path, self.keras_home, self.use_tta),
            daemon=True,
        )
        proc.start()
        child_conn.close()
        try:
            if not parent_conn.poll(90.0):
                raise RuntimeError("Timed out waiting for Keras worker subprocess startup.")
            msg = parent_conn.recv()
            if not isinstance(msg, dict) or not msg.get("ready"):
                raise RuntimeError(msg.get("error", "Keras worker failed to start.") if isinstance(msg, dict) else "Invalid worker handshake.")
            self.device = str(msg.get("device") or self.device)
            return {"proc": proc, "conn": parent_conn}
        except Exception:
            try:
                parent_conn.close()
            except Exception:
                pass
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2.0)
            raise

    @staticmethod
    def _stop_worker(slot: dict[str, Any]) -> None:
        conn = slot.get("conn")
        proc = slot.get("proc")
        if conn is not None:
            try:
                conn.send({"cmd": "shutdown"})
            except Exception:
                pass
            try:
                conn.close()
            except Exception:
                pass
        if proc is not None:
            try:
                proc.join(timeout=3.0)
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=2.0)
            except Exception:
                pass

    def load(self) -> None:
        with self._lifecycle_lock:
            with self._pool_cond:
                if self._slots:
                    self.model = True
                    return
                self._unloaded = False
            with open(self.vocab_path, "r", encoding="utf-8") as f:
                self.vocab = json.load(f)
            self.adapter = self.model_path

            loaded_slots: list[dict[str, Any]] = []
            try:
                for _ in range(self.min_workers):
                    w = self._spawn_worker()
                    loaded_slots.append({
                        "id": self._next_slot_id,
                        "proc": w["proc"],
                        "conn": w["conn"],
                        "busy": False,
                        "last_used": time.monotonic(),
                    })
                    self._next_slot_id += 1
            except Exception:
                for s in loaded_slots:
                    self._stop_worker(s)
                raise
            with self._pool_cond:
                if self._unloaded:
                    aborted = loaded_slots
                else:
                    aborted = []
                    self._slots = loaded_slots
                    self.model = True if self._slots else None
                    self._pool_cond.notify_all()
            for s in aborted:
                self._stop_worker(s)

    def unload(self) -> None:
        with self._lifecycle_lock:
            with self._pool_cond:
                self._unloaded = True
                victims = list(self._slots)
                self._slots.clear()
                self.model = None
                self._pool_cond.notify_all()
            for v in victims:
                self._stop_worker(v)
            self._cleanup_cuda()

    def _acquire_slot(self) -> dict[str, Any]:
        dead_victims: list[dict[str, Any]] = []
        with self._pool_cond:
            while True:
                if self._unloaded:
                    raise RuntimeError("OCR model is not loaded.")
                for slot in list(self._slots):
                    if not slot["busy"]:
                        proc = slot.get("proc")
                        if proc is not None and not proc.is_alive():
                            self._slots.remove(slot)
                            dead_victims.append(slot)
                            continue
                        slot["busy"] = True
                        slot["last_used"] = time.monotonic()
                        if dead_victims:
                            self.model = True if self._slots else None
                        break
                else:
                    slot = None

                if slot is not None:
                    break

                if len(self._slots) + self._loading_count < self.max_workers:
                    self._loading_count += 1
                    break

                self._pool_cond.wait(timeout=0.5)

        for dv in dead_victims:
            self._stop_worker(dv)

        if slot is not None:
            return slot

        try:
            w = self._spawn_worker()
        except Exception:
            with self._pool_cond:
                self._loading_count -= 1
                self._pool_cond.notify_all()
            raise

        aborted = False
        with self._pool_cond:
            self._loading_count -= 1
            if self._unloaded:
                aborted = True
                self._pool_cond.notify_all()
            else:
                new_slot = {
                    "id": self._next_slot_id,
                    "proc": w["proc"],
                    "conn": w["conn"],
                    "busy": True,
                    "last_used": time.monotonic(),
                }
                self._next_slot_id += 1
                self._slots.append(new_slot)
                self.model = True if self._slots else None
                self._pool_cond.notify_all()
                return new_slot
        if aborted:
            self._stop_worker(w)
            raise RuntimeError("OCR model was unloaded.")

    def _release_slot(self, slot: dict[str, Any], broken: bool = False) -> None:
        removed = False
        with self._pool_cond:
            slot["busy"] = False
            slot["last_used"] = time.monotonic()
            if (broken or len(self._slots) > self.max_workers) and slot in self._slots:
                self._slots.remove(slot)
                removed = True
            self.model = True if self._slots else None
            self._pool_cond.notify_all()
        if removed:
            self._stop_worker(slot)

    def reap_idle_workers(self) -> int:
        now = time.monotonic()
        victims: list[dict[str, Any]] = []
        with self._pool_cond:
            while len(self._slots) > self.min_workers:
                victim = next(
                    (s for s in self._slots if not s["busy"] and (now - s["last_used"]) >= self.idle_timeout_s),
                    None,
                )
                if victim is None:
                    break
                self._slots.remove(victim)
                victims.append(victim)
            if victims:
                self.model = True if self._slots else None
                self._pool_cond.notify_all()
        for v in victims:
            self._stop_worker(v)
        return len(victims)

    def apply_pool_limits(self) -> None:
        victims: list[dict[str, Any]] = []
        to_load = 0
        with self._pool_cond:
            if self._unloaded:
                return
            while len(self._slots) > self.max_workers:
                victim = next((s for s in reversed(self._slots) if not s["busy"]), None)
                if victim is None:
                    break
                self._slots.remove(victim)
                victims.append(victim)
            deficit = self.min_workers - (len(self._slots) + self._loading_count)
            if deficit > 0:
                to_load = deficit
                self._loading_count += to_load
            self.model = True if self._slots else None
            self._pool_cond.notify_all()
        for v in victims:
            self._stop_worker(v)
        if to_load > 0:
            new_workers: list[dict[str, Any]] = []
            discarded: list[dict[str, Any]] = []
            try:
                for _ in range(to_load):
                    new_workers.append(self._spawn_worker())
            finally:
                with self._pool_cond:
                    self._loading_count -= to_load
                    if self._unloaded:
                        discarded = new_workers
                    else:
                        for nw in new_workers:
                            self._slots.append({
                                "id": self._next_slot_id,
                                "proc": nw["proc"],
                                "conn": nw["conn"],
                                "busy": False,
                                "last_used": time.monotonic(),
                            })
                            self._next_slot_id += 1
                        self.model = True if self._slots else None
                    self._pool_cond.notify_all()
            for nw in discarded:
                self._stop_worker(nw)

    def pool_stats(self) -> dict[str, Any]:
        with self._pool_cond:
            loaded = len(self._slots)
            busy = sum(1 for s in self._slots if s["busy"])
            loading = self._loading_count
        return {
            "loaded": loaded,
            "busy": busy,
            "loading": loading,
            "min_workers": self.min_workers,
            "max_workers": self.max_workers,
            "idle_timeout_s": self.idle_timeout_s,
        }

    def predict_with_metadata(
        self,
        pil_img: Image.Image,
        min_mean_prob: Optional[float] = None,
        min_token_prob: Optional[float] = None,
        max_hw_ratio: Optional[float] = None,
        beam_size: Optional[int] = None,
        use_tta: Optional[bool] = None,
        clean_rgb: Optional[bool] = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        eff_max_hw = self.max_hw_ratio if max_hw_ratio is None else float(max_hw_ratio)
        eff_min_mean = self.min_mean_prob if min_mean_prob is None else float(min_mean_prob)
        eff_min_tok = self.min_token_prob if min_token_prob is None else float(min_token_prob)
        eff_beam_size = self.beam_size if beam_size is None else max(1, min(int(beam_size), 16))
        eff_use_tta = self.use_tta if use_tta is None else bool(use_tta)
        eff_clean_rgb = self.clean_rgb if clean_rgb is None else bool(clean_rgb)

        rgb_img = pil_img.convert("RGB")
        payload = {
            "cmd": "predict",
            "rgb_bytes": rgb_img.tobytes(),
            "width": rgb_img.width,
            "height": rgb_img.height,
            "clean_rgb": eff_clean_rgb,
            "use_tta": eff_use_tta,
            "beam_size": eff_beam_size,
            "max_hw_ratio": eff_max_hw,
            "min_mean_prob": eff_min_mean,
            "min_token_prob": eff_min_tok,
        }
        slot = self._acquire_slot()
        broken = False
        try:
            slot["conn"].send(payload)
            if not slot["conn"].poll(90.0):
                broken = True
                raise RuntimeError("Keras worker timed out during inference.")
            resp = slot["conn"].recv()
            if not isinstance(resp, dict) or not resp.get("ok"):
                raise RuntimeError(resp.get("error", "Keras worker inference failed.") if isinstance(resp, dict) else "Invalid worker response.")
            return resp["result"]
        except (EOFError, BrokenPipeError, OSError):
            broken = True
            raise
        finally:
            self._release_slot(slot, broken=broken)


def _create_backend(name: str) -> BaseOcrBackend:
    normalized = name.strip().lower()
    if normalized == "qwen":
        return QwenOcrBackend()
    if normalized == "keras":
        return KerasOcrBackend()
    raise ValueError(f"Unsupported OCR_BACKEND '{name}'. Expected 'qwen' or 'keras'.")


_backend: Optional[BaseOcrBackend] = None
_infer_lock = asyncio.Lock()
_recent_predictions: deque[dict[str, Any]] = deque(maxlen=25)


def _parse_smi_float(val: str) -> Optional[float]:
    cleaned = val.strip()
    if not cleaned or cleaned.upper() in {"N/A", "[N/A]", "NONE"}:
        return None
    try:
        return round(float(cleaned), 1)
    except ValueError:
        return None


def _gpu_stats() -> dict[str, Any]:
    stats: dict[str, Any] = {
        "available": False,
        "device_name": "cpu",
        "allocated_mb": 0.0,
        "reserved_mb": 0.0,
        "total_mb": 0.0,
        "utilization_pct": None,
        "vram_used_mb": None,
        "vram_total_mb": None,
        "vram_pct": None,
        "temperature_c": None,
        "power_w": None,
        "power_limit_w": None,
    }
    try:
        import torch

        if torch.cuda.is_available():
            idx = torch.cuda.current_device()
            props = torch.cuda.get_device_properties(idx)
            total_mb = round(props.total_memory / (1024 * 1024), 1)
            stats.update({
                "available": True,
                "device_name": props.name,
                "allocated_mb": round(torch.cuda.memory_allocated(idx) / (1024 * 1024), 1),
                "reserved_mb": round(torch.cuda.memory_reserved(idx) / (1024 * 1024), 1),
                "total_mb": total_mb,
                "vram_total_mb": total_mb,
            })
    except Exception:
        pass

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw,power.limit",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=2.0,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
            if len(parts) >= 7:
                vram_used = _parse_smi_float(parts[2])
                vram_total = _parse_smi_float(parts[3]) or stats["vram_total_mb"]
                vram_pct = round((vram_used / vram_total) * 100.0, 1) if (vram_used is not None and vram_total) else None
                stats.update({
                    "available": True,
                    "device_name": parts[0] or stats["device_name"],
                    "utilization_pct": _parse_smi_float(parts[1]),
                    "vram_used_mb": vram_used,
                    "vram_total_mb": vram_total,
                    "vram_pct": vram_pct,
                    "temperature_c": _parse_smi_float(parts[4]),
                    "power_w": _parse_smi_float(parts[5]),
                    "power_limit_w": _parse_smi_float(parts[6]),
                })
    except Exception:
        pass

    return stats


def _status_payload() -> dict[str, Any]:
    loaded = _backend is not None and getattr(_backend, "model", None) is not None
    return {
        "backend": _backend.name if _backend is not None else os.getenv("OCR_BACKEND", "qwen"),
        "model_loaded": loaded,
        "device": _backend.device if _backend is not None else "unknown",
        "adapter": _backend.adapter if _backend is not None else None,
        "config": _backend.get_config() if _backend is not None else {},
        "pool": _backend.pool_stats() if _backend is not None else None,
        "gpu": _gpu_stats(),
        "recent_predictions": list(_recent_predictions),
    }


class SwitchBackendRequest(BaseModel):
    backend: str


async def _idle_reaper_loop() -> None:
    while True:
        await asyncio.sleep(10)
        if _backend is not None:
            try:
                await asyncio.to_thread(_backend.reap_idle_workers)
            except Exception:
                pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _backend
    backend_name = os.getenv("OCR_BACKEND", "qwen")
    backend = _create_backend(backend_name)
    if not _env_bool("OCR_SKIP_MODEL_LOAD", False):
        backend.load()
    _backend = backend
    reaper_task = asyncio.create_task(_idle_reaper_loop())
    try:
        yield
    finally:
        reaper_task.cancel()
        try:
            await reaper_task
        except asyncio.CancelledError:
            pass
        if _backend is not None:
            try:
                _backend.unload()
            except Exception:
                pass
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
        "pool": _backend.pool_stats(),
        "gpu": _gpu_stats(),
    }


@app.get("/config")
def get_config() -> dict[str, Any]:
    return _status_payload()


@app.patch("/config")
async def update_config(updates: dict[str, Any] = Body(...)) -> dict[str, Any]:
    if _backend is None:
        raise HTTPException(status_code=503, detail="OCR backend not initialized.")
    try:
        if isinstance(_backend, KerasOcrBackend):
            await asyncio.to_thread(_backend.update_config, updates)
        else:
            async with _infer_lock:
                await asyncio.to_thread(_backend.update_config, updates)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid config value: {exc}") from exc
    return _status_payload()


@app.post("/load")
async def load_backend() -> dict[str, Any]:
    if _backend is None:
        raise HTTPException(status_code=503, detail="OCR backend not initialized.")
    if isinstance(_backend, KerasOcrBackend):
        if not _backend._slots:
            await asyncio.to_thread(_backend.load)
    else:
        async with _infer_lock:
            if getattr(_backend, "model", None) is None:
                await asyncio.to_thread(_backend.load)
    return _status_payload()


@app.post("/unload")
async def unload_backend() -> dict[str, Any]:
    if _backend is None:
        raise HTTPException(status_code=503, detail="OCR backend not initialized.")
    if isinstance(_backend, KerasOcrBackend):
        await asyncio.to_thread(_backend.unload)
    else:
        async with _infer_lock:
            if getattr(_backend, "model", None) is not None:
                await asyncio.to_thread(_backend.unload)
    return _status_payload()


@app.post("/switch-backend")
async def switch_backend(body: SwitchBackendRequest) -> dict[str, Any]:
    global _backend
    target = body.backend.strip().lower()
    if target not in {"qwen", "keras"}:
        raise HTTPException(status_code=400, detail="Backend must be 'qwen' or 'keras'.")

    async with _infer_lock:
        if _backend is not None and _backend.name == target and getattr(_backend, "model", None) is not None:
            return _status_payload()
        if _backend is not None:
            _backend.unload()
            _backend = None
        new_backend = _create_backend(target)
        await asyncio.to_thread(new_backend.load)
        _backend = new_backend
    return _status_payload()


@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    min_mean_prob: Optional[float] = None,
    min_token_prob: Optional[float] = None,
    max_hw_ratio: Optional[float] = None,
    beam_size: Optional[int] = None,
    use_tta: Optional[bool] = None,
    clean_rgb: Optional[bool] = None,
    num_beams: Optional[int] = None,
    max_new_tokens: Optional[int] = None,
    repetition_penalty: Optional[float] = None,
) -> dict[str, Any]:
    backend = _backend
    if backend is None or getattr(backend, "model", None) is None:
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
    if isinstance(backend, KerasOcrBackend):
        result = await asyncio.to_thread(
            backend.predict_with_metadata,
            pil_img,
            min_mean_prob=min_mean_prob,
            min_token_prob=min_token_prob,
            max_hw_ratio=max_hw_ratio,
            beam_size=beam_size,
            use_tta=use_tta,
            clean_rgb=clean_rgb,
            num_beams=num_beams,
            max_new_tokens=max_new_tokens,
            repetition_penalty=repetition_penalty,
        )
    else:
        async with _infer_lock:
            result = await asyncio.to_thread(
                backend.predict_with_metadata,
                pil_img,
                min_mean_prob=min_mean_prob,
                min_token_prob=min_token_prob,
                max_hw_ratio=max_hw_ratio,
                beam_size=beam_size,
                use_tta=use_tta,
                clean_rgb=clean_rgb,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
                repetition_penalty=repetition_penalty,
            )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    _recent_predictions.appendleft({
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "backend": backend.name,
        "latency_ms": round(elapsed_ms, 1),
        "latex": result["latex"],
        "confidence": result["confidence"],
        "fallback_reason": result["fallback_reason"],
    })

    return {
        "latex": result["latex"],
        "backend": backend.name,
        "latency_ms": round(elapsed_ms, 1),
        "confidence": result["confidence"],
        "min_token_prob": result["min_token_prob"],
        "needs_fallback": result["needs_fallback"],
        "fallback_reason": result["fallback_reason"],
    }
