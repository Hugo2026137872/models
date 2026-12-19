"""Zero-shot & LoRA-tuned Qwen2.5-VL-3B-Instruct evaluation for handwritten math photos."""

import argparse
import base64
import html
import io
import json
import os
from pathlib import Path
import re
import sys
from typing import List, Optional, Tuple
import webbrowser

QWEN_DIR = Path(__file__).resolve().parent
ROOT = QWEN_DIR.parent
sys.path.insert(0, str(ROOT))

HF_CACHE = ROOT / "data" / "hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE))

import numpy as np
from peft import PeftModel
from PIL import Image, ImageOps
import torch
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from augmentations import clean_photo_rgb

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_DATA_DIR = ROOT / "data" / "hme100k"
PROMPT = "Transcribe this handwritten mathematical equation into exact LaTeX. Output only the LaTeX formula."
TOKEN_PATTERN = re.compile(r"\\[a-zA-Z]+|\\[^\s]|[^\s]")


def edit_distance(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev if a[i - 1] == b[j - 1] else 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def token_accuracy_pct(pred: str, gt: str) -> float:
    pt = TOKEN_PATTERN.findall(pred)
    gt_t = TOKEN_PATTERN.findall(gt)
    denom = max(len(pt), len(gt_t), 1)
    return (1.0 - edit_distance(pt, gt_t) / denom) * 100.0


def normalize_string(s: str) -> str:
    return "".join(s.split())


def strip_latex_wrappers(text: str) -> str:
    s = text.strip()
    s = re.sub(r"^```(?:latex|tex)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    s = s.strip()
    for open_d, close_d in (("$$", "$$"), ("\\[", "\\]"), ("\\(", "\\)"), ("$", "$")):
        if s.startswith(open_d) and s.endswith(close_d) and len(s) > len(open_d) + len(close_d):
            s = s[len(open_d) : -len(close_d)].strip()
    return s


def encode_png_data_uri(pil_img: Image.Image) -> str:
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


@torch.no_grad()
def predict_one(
    model,
    processor,
    pil_img: Image.Image,
    max_new_tokens: int = 192,
    repetition_penalty: float = 1.0,
    num_beams: int = 1,
) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": pil_img},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[pil_img], padding=True, return_tensors="pt").to(model.device)
    gen_kwargs = {"max_new_tokens": max_new_tokens, "do_sample": False}
    if repetition_penalty != 1.0:
        gen_kwargs["repetition_penalty"] = repetition_penalty
    if num_beams > 1:
        gen_kwargs["num_beams"] = int(num_beams)
    gen_ids = model.generate(**inputs, **gen_kwargs)
    trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
    raw_out = processor.batch_decode(trimmed, skip_special_tokens=True)[0]
    return strip_latex_wrappers(raw_out)


def _make_card(name: str, raw_src: str, pred: str, gt: Optional[str]) -> Tuple[str, bool, Optional[float]]:
    ok = False
    tok_acc: Optional[float] = None
    if gt is not None:
        ok = normalize_string(pred) == normalize_string(gt)
        tok_acc = token_accuracy_pct(pred, gt)
        badge_cls = "badge-success" if ok else "badge-danger"
        badge_txt = f"EXACT MATCH (100%)" if ok else f"MISMATCH ({tok_acc:.1f}% tok)"
        badge = f'<span class="badge {badge_cls}">{badge_txt}</span>'
        gt_html = f'<div style="margin-top:12px;font-weight:bold;">Ground Truth:</div><div class="raw-latex" style="background:#383a59;color:#50fa7b;">{html.escape(gt)}</div>'
    else:
        badge = '<span class="badge badge-info">UNLABELED</span>'
        gt_html = ""

    card = (
        f'<div class="card"><div class="image-container"><div><b>{html.escape(name)}</b></div>'
        f'<img src="{raw_src}"></div>'
        f'<div class="latex-container">{badge}<div><b>Prediction:</b></div><div class="rendered-math">\\[ {pred} \\]</div>'
        f'<div class="raw-latex">{html.escape(pred)}</div>{gt_html}</div></div>'
    )
    return card, ok, tok_acc


def _build_dashboard_html(
    model_label: str,
    clean: bool,
    cards: List[str],
    exact_matches: int,
    evaluated: int,
    mean_tok_acc: Optional[float],
    has_gt: bool,
) -> str:
    header = """<!DOCTYPE html><html><head><meta charset="utf-8">
        <title>Qwen2.5-VL-3B HME100K Evaluation</title>
        <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
        <style>
            body { font-family: Arial, sans-serif; padding: 20px; background: #f4f5f7; color: #333; }
            h1 { text-align: center; color: #2c3e50; }
            .summary-box { background: white; padding: 15px; border-radius: 8px; max-width: 820px; margin: 0 auto 25px auto; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
            .card { background: white; padding: 20px; margin-bottom: 20px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); display: flex; align-items: center; gap: 30px; }
            .image-container { flex: 0 0 360px; text-align: center; }
            .image-container img { max-width: 100%; border: 1px solid #ddd; border-radius: 5px; }
            .latex-container { flex: 1; min-width: 0; }
            .badge { display: inline-block; padding: 5px 10px; border-radius: 5px; font-weight: bold; font-size: 0.9em; margin-bottom: 10px; }
            .badge-success { background: #d4edda; color: #155724; }
            .badge-danger { background: #f8d7da; color: #721c24; }
            .badge-info { background: #d1ecf1; color: #0c5460; }
            .raw-latex { background: #282a36; color: #f8f8f2; padding: 10px; border-radius: 5px; font-family: monospace; word-wrap: break-word; font-size: 13px; margin-top: 4px; }
            .rendered-math { font-size: 1.5em; overflow-x: auto; padding: 8px; background: #e8f4f8; border-radius: 5px; margin-top: 4px; }
        </style></head><body><h1>Qwen2.5-VL-3B Handwritten Math Evaluation</h1>"""
    pct = (exact_matches / evaluated * 100.0) if evaluated else 0.0
    if has_gt:
        tok_part = f" | <b>Mean Token Acc:</b> {mean_tok_acc:.1f}%" if mean_tok_acc is not None else ""
        score_str = f"<b>Exact Match:</b> {exact_matches}/{evaluated} ({pct:.1f}%){tok_part}"
    else:
        score_str = f"<b>Evaluated:</b> {evaluated} unlabeled photos"
    summary = (
        f'<div class="summary-box"><b>Model:</b> {html.escape(model_label)} | '
        f'<b>Clean RGB:</b> {clean}<br>{score_str}</div>'
    )
    return header + summary + "".join(cards) + "</body></html>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate Qwen2.5-VL-3B (zero-shot or LoRA) on math photos.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter", type=Path, default=None, help="Optional LoRA adapter directory.")
    parser.add_argument("--image", type=Path, default=None, help="Single photo path.")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "test_photos")
    parser.add_argument("--jsonl", type=Path, default=None)
    parser.add_argument("--unlabeled", action="store_true")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate held-out HME100K test split.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-samples", type=int, default=200, help="Max samples for --eval-test (0 = all).")
    parser.add_argument("--clean", action="store_true", help="Apply clean_photo_rgb before inference.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output", type=Path, default=QWEN_DIR / "review_dashboard.html")
    parser.add_argument("--no-open", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    use_cuda = (args.device == "cuda") or (args.device == "auto" and torch.cuda.is_available())
    dtype = torch.bfloat16 if use_cuda else torch.float32
    device_map = "cuda:0" if use_cuda else "cpu"

    model_label = f"{args.model_id}" + (f" + {args.adapter.name}" if args.adapter else " (zero-shot)")
    print(f"Loading {model_label} on {device_map} ({dtype})...")
    processor = AutoProcessor.from_pretrained(
        args.model_id,
        min_pixels=128 * 256,
        max_pixels=256 * 512,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=dtype,
        attn_implementation="sdpa",
        device_map=device_map,
        use_kernels=False,
    )
    if args.adapter is not None:
        if not args.adapter.exists():
            raise FileNotFoundError(f"LoRA adapter not found: {args.adapter}")
        model = PeftModel.from_pretrained(model, str(args.adapter))
    model.eval()

    if args.image is not None:
        if not args.image.exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        with Image.open(args.image) as raw_img:
            pil_img = ImageOps.exif_transpose(raw_img).convert("RGB")
        if args.clean:
            pil_img = Image.fromarray(clean_photo_rgb(np.asarray(pil_img, dtype=np.uint8)), mode="RGB")
        pred = predict_one(model, processor, pil_img)
        print(f"Prediction: {pred}")
        return

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results_jsonl = out_path.with_suffix(".jsonl")
    cards: List[str] = []
    eval_rows: List[dict] = []
    tok_accs: List[float] = []
    exact_matches = 0
    evaluated = 0
    has_gt = False

    if args.eval_test:
        has_gt = True
        labels_path = args.data_dir / "test_labels.jsonl"
        shard_paths = sorted(args.data_dir.glob("test_shard_*.npz"))
        if not labels_path.exists() or not shard_paths:
            raise FileNotFoundError(f"Test split not found in {args.data_dir}")
        records = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        limit = len(records) if args.max_samples <= 0 else min(args.max_samples, len(records))

        idx_global = 0
        for sp in shard_paths:
            if idx_global >= limit:
                break
            with np.load(sp, allow_pickle=False) as d:
                imgs = np.asarray(d["images"], dtype=np.uint8)
            for local_i in range(len(imgs)):
                if idx_global >= limit:
                    break
                raw_u8 = imgs[local_i]
                proc_u8 = clean_photo_rgb(raw_u8) if args.clean else raw_u8
                pil_img = Image.fromarray(proc_u8, mode="RGB")
                pred = predict_one(model, processor, pil_img)
                gt = records[idx_global]["label"]

                raw_src = encode_png_data_uri(Image.fromarray(raw_u8, mode="RGB"))
                card, ok, ta = _make_card(f"test_{idx_global:05d}", raw_src, pred, gt)
                if len(cards) < 100:
                    cards.append(card)
                eval_rows.append({"name": f"test_{idx_global:05d}", "pred": pred, "gt": gt, "exact": bool(ok)})
                if ta is not None:
                    tok_accs.append(ta)
                exact_matches += int(ok)
                evaluated += 1
                idx_global += 1
                if evaluated % 25 == 0:
                    print(f"Evaluated {evaluated}/{limit} (EM={exact_matches / evaluated:.1%}, TokAcc={np.mean(tok_accs):.1f}%)")
    else:
        if not args.image_dir.exists():
            raise FileNotFoundError(f"Image directory not found: {args.image_dir}")
        jsonl_path = args.jsonl
        if jsonl_path is None and not args.unlabeled:
            candidate = args.image_dir / "real_labels.jsonl"
            if candidate.exists():
                jsonl_path = candidate
        if jsonl_path is not None and jsonl_path.exists():
            has_gt = True
            records = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        else:
            exts = {".jpg", ".jpeg", ".png"}
            records = [{"image": p.name, "label": None} for p in sorted(args.image_dir.iterdir()) if p.suffix.lower() in exts]

        for rec in records:
            img_path = args.image_dir / rec["image"]
            if not img_path.exists():
                continue
            with Image.open(img_path) as raw_img:
                pil_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            if args.clean:
                pil_img = Image.fromarray(clean_photo_rgb(np.asarray(pil_img, dtype=np.uint8)), mode="RGB")
            pred = predict_one(model, processor, pil_img)
            gt = rec.get("label")
            ext = img_path.suffix.lower().replace(".", "")
            ext = "jpeg" if ext == "jpg" else ext
            raw_src = f"data:image/{ext};base64," + base64.b64encode(img_path.read_bytes()).decode("utf-8")
            card, ok, ta = _make_card(rec["image"], raw_src, pred, gt)
            cards.append(card)
            if gt is not None:
                eval_rows.append({"name": rec["image"], "pred": pred, "gt": gt, "exact": bool(ok)})
            if ta is not None:
                tok_accs.append(ta)
            exact_matches += int(ok)
            evaluated += 1
            print(f"[{evaluated}/{len(records)}] {rec['image']} -> {pred}")

    mean_ta = float(np.mean(tok_accs)) if tok_accs else None
    out_path.write_text(
        _build_dashboard_html(model_label, args.clean, cards, exact_matches, evaluated, mean_ta, has_gt),
        encoding="utf-8",
    )
    if eval_rows:
        results_jsonl.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
            encoding="utf-8",
        )
        print(f"Saved {len(eval_rows)} results -> {results_jsonl}")

    pct = (exact_matches / evaluated * 100.0) if evaluated else 0.0
    if has_gt:
        print(f"Completed! -> {out_path} (EM: {exact_matches}/{evaluated} = {pct:.1f}%, Mean TokAcc: {mean_ta:.1f}%)")
    else:
        print(f"Completed! -> {out_path} ({evaluated} photos)")
    if not args.no_open:
        webbrowser.open("file://" + os.path.realpath(out_path))


if __name__ == "__main__":
    main()
