"""Keras 3 RGB inference script with cached encoder, beam search, and color-preserving photo cleaning."""

import argparse
import base64
import html
import io
import json
import os
from pathlib import Path
from typing import List, Optional, Tuple
import webbrowser

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KERAS_HOME", str(ROOT / ".keras_home"))

import cv2
import keras
import numpy as np
from PIL import Image, ImageOps
import torch

from augmentations import _border_median_rgb, clean_photo_rgb, resize_pad_rgb
import model as _model_defs  # noqa: F401  registers custom Keras classes

DEFAULT_DATA_DIR = ROOT / "data" / "hme100k"


def preprocess_image(
    image_path: Path,
    target_h: int = 128,
    target_w: int = 512,
    apply_clean: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    with Image.open(image_path) as raw_img:
        img = ImageOps.exif_transpose(raw_img).convert("RGB")

    img_np = np.asarray(img, dtype=np.uint8)
    if apply_clean:
        img_np = clean_photo_rgb(img_np)

    final_u8 = resize_pad_rgb(img_np, target_h=target_h, target_w=target_w)
    batch_arr = final_u8.astype(np.float32)[None, :, :, :]
    return batch_arr, final_u8


def make_tta_views(base_u8: np.ndarray, use_tta: bool = True) -> np.ndarray:
    """Build (V, H, W, 3) float32 views: original + (-1.5 deg, +1.5 deg) micro-tilts."""
    if not use_tta:
        return base_u8.astype(np.float32)[None, :, :, :]
    h, w = base_u8.shape[:2]
    border_val = _border_median_rgb(base_u8)
    views = [base_u8]
    for angle in (-1.5, 1.5):
        mat = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), angle, 1.0)
        rot = cv2.warpAffine(
            base_u8,
            mat,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=border_val,
        )
        views.append(rot)
    return np.stack(views, axis=0).astype(np.float32)


def beam_search_decode(
    models,
    image_views: np.ndarray,
    vocab: dict,
    beam_size: int = 6,
    max_length: int = 160,
    length_penalty: float = 0.0,
    ban_ids: Optional[List[int]] = None,
    return_details: bool = False,
):
    if not isinstance(models, (list, tuple)):
        models = [models]
    inverse_vocab = {int(idx): tok for tok, idx in vocab.items()}
    bos_id = int(vocab["<BOS>"])
    eos_id = int(vocab["<EOS>"])

    if image_views.ndim == 3:
        image_views = image_views[None, :, :, :]
    num_views = int(image_views.shape[0])
    memories_list = [m.encode(image_views, training=False) for m in models]

    def _avg_log_probs(dec_batch: np.ndarray) -> np.ndarray:
        n_active = dec_batch.shape[0]
        if num_views > 1:
            dec_in = np.repeat(dec_batch, num_views, axis=0)
        else:
            dec_in = dec_batch

        model_lps = []
        for m, memories in zip(models, memories_list):
            if num_views > 1:
                mem_in = keras.ops.tile(memories, (n_active, 1, 1))
            else:
                mem_in = keras.ops.repeat(memories, n_active, axis=0)
            logits = keras.ops.convert_to_numpy(m.decode(dec_in, mem_in, training=False))
            step_logits = logits[:, -1, :].reshape(n_active, num_views, -1)
            if ban_ids:
                step_logits[:, :, ban_ids] = -1e9
            step_logits = step_logits - np.max(step_logits, axis=-1, keepdims=True)
            log_probs = step_logits - np.log(np.sum(np.exp(step_logits), axis=-1, keepdims=True))
            model_lps.append(log_probs.mean(axis=1))
        return np.mean(model_lps, axis=0)

    def _format_output(seq: List[int], step_lps: List[float]):
        pred_str = "".join(inverse_vocab[t] for t in seq[1:])
        if not return_details:
            return pred_str
        mean_lp = float(np.mean(step_lps)) if step_lps else -999.0
        min_lp = float(np.min(step_lps)) if step_lps else -999.0
        details = {
            "mean_logprob": mean_lp,
            "min_logprob": min_lp,
            "mean_prob": float(np.exp(mean_lp)) if step_lps else 0.0,
            "min_prob": float(np.exp(min_lp)) if step_lps else 0.0,
            "has_unk": "<UNK>" in pred_str,
            "num_tokens": len(seq) - 1,
        }
        return pred_str, details

    if beam_size <= 1:
        seq = [bos_id]
        step_lps: List[float] = []
        for _ in range(max_length - 1):
            dec = np.asarray([seq], dtype=np.int32)
            lp = _avg_log_probs(dec)
            next_id = int(np.argmax(lp[0]))
            if next_id == eos_id:
                break
            seq.append(next_id)
            step_lps.append(float(lp[0, next_id]))
        return _format_output(seq, step_lps)

    beams = [([bos_id], 0.0, False, [])]
    for _ in range(max_length - 1):
        active = [b for b in beams if not b[2]]
        if not active:
            break

        dec_batch = np.asarray([b[0] for b in active], dtype=np.int32)
        log_probs = _avg_log_probs(dec_batch)

        candidates = [b for b in beams if b[2]]
        for row_idx, (seq, score, _, step_lps) in enumerate(active):
            top_ids = np.argpartition(log_probs[row_idx], -beam_size)[-beam_size:]
            for tok_id in top_ids:
                tok_id = int(tok_id)
                tok_lp = float(log_probs[row_idx, tok_id])
                new_score = score + tok_lp
                if tok_id == eos_id:
                    candidates.append((seq, new_score, True, step_lps))
                else:
                    candidates.append((seq + [tok_id], new_score, False, step_lps + [tok_lp]))

        def norm_score(item):
            if length_penalty == 0.0:
                return item[1]
            length = max(1, len(item[0]) - 1)
            return item[1] / (length ** length_penalty)

        candidates.sort(key=norm_score, reverse=True)
        beams = candidates[:beam_size]

    best_seq = beams[0][0]
    best_step_lps = beams[0][3]
    return _format_output(best_seq, best_step_lps)


def normalize_string(s: str) -> str:
    return "".join(s.split())


def encode_png_data_uri(rgb_u8: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb_u8, mode="RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")


def _build_dashboard_html(
    checkpoint_label: str,
    beam_size: int,
    apply_clean: bool,
    cards: List[str],
    exact_matches: int,
    evaluated: int,
    has_gt: bool,
) -> str:
    header = """<!DOCTYPE html><html><head><meta charset="utf-8">
        <title>Keras HME100K RGB Evaluation</title>
        <script id="MathJax-script" async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script>
        <style>
            body { font-family: Arial, sans-serif; padding: 20px; background: #f4f5f7; color: #333; }
            h1 { text-align: center; color: #2c3e50; }
            .summary-box { background: white; padding: 15px; border-radius: 8px; max-width: 780px; margin: 0 auto 25px auto; text-align: center; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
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
        </style></head><body><h1>Keras 3 HME100K RGB Evaluation</h1>"""
    pct = (exact_matches / evaluated * 100.0) if evaluated else 0.0
    score_str = f"<b>Score:</b> {exact_matches}/{evaluated} ({pct:.1f}%)" if has_gt else f"<b>Evaluated:</b> {evaluated} unlabeled photos"
    summary = (
        f'<div class="summary-box"><b>Checkpoint:</b> {html.escape(checkpoint_label)} | '
        f'<b>Beam:</b> {beam_size} | <b>Clean RGB:</b> {apply_clean}<br>{score_str}</div>'
    )
    return header + summary + "".join(cards) + "</body></html>"


def _make_card(name: str, raw_src: str, prep_u8: np.ndarray, pred: str, gt: Optional[str]) -> Tuple[str, bool]:
    ok = False
    if gt is not None:
        ok = normalize_string(pred) == normalize_string(gt)
        badge = '<span class="badge badge-success">EXACT MATCH</span>' if ok else '<span class="badge badge-danger">MISMATCH</span>'
        gt_html = f'<div style="margin-top:12px;font-weight:bold;">Ground Truth:</div><div class="raw-latex" style="background:#383a59;color:#50fa7b;">{html.escape(gt)}</div>'
    else:
        badge = '<span class="badge badge-info">UNLABELED</span>'
        gt_html = ""

    prep_src = encode_png_data_uri(prep_u8)
    card = (
        f'<div class="card"><div class="image-container"><div><b>{html.escape(name)}</b></div>'
        f'<img src="{raw_src}"><div style="margin-top:8px;">Model Input (512x128 RGB):</div><img src="{prep_src}"></div>'
        f'<div class="latex-container">{badge}<div><b>Prediction:</b></div><div class="rendered-math">\\[ {pred} \\]</div>'
        f'<div class="raw-latex">{html.escape(pred)}</div>{gt_html}</div></div>'
    )
    return card, ok


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Keras 3 HME100K RGB photo inference.")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "checkpoints" / "best.keras")
    parser.add_argument("--ensemble", type=Path, nargs="+", default=None, help="Additional .keras checkpoints to ensemble with --checkpoint.")
    parser.add_argument("--vocab", type=Path, default=ROOT / "checkpoints" / "vocabulary.json")
    parser.add_argument("--image", type=Path, default=None, help="Single photo path to transcribe.")
    parser.add_argument("--image-dir", type=Path, default=ROOT / "test_photos", help="Directory of photos to evaluate.")
    parser.add_argument("--jsonl", type=Path, default=None, help="Optional JSONL with image/label pairs for --image-dir.")
    parser.add_argument("--unlabeled", action="store_true", help="Ignore real_labels.jsonl and treat --image-dir as unlabeled.")
    parser.add_argument("--eval-test", action="store_true", help="Evaluate held-out data/hme100k/test split.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--max-samples", type=int, default=200, help="Max samples for --eval-test (0 = all).")
    parser.add_argument("--beam-size", type=int, default=6)
    parser.add_argument("--length-penalty", type=float, default=0.0)
    parser.add_argument("--no-tta", action="store_true", help="Disable 3-view test-time augmentation.")
    parser.add_argument("--mask-cjk", action="store_true", help="Mask <UNK> and non-ASCII CJK tokens during decoding.")
    parser.add_argument("--no-clean", action="store_true")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--output", type=Path, default=None, help="HTML dashboard path (default: review_dashboard.html for batch runs).")
    parser.add_argument("--no-open", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cpu":
        torch.cuda.is_available = lambda: False

    ckpt_paths = [args.checkpoint] + (args.ensemble or [])
    for cp in ckpt_paths:
        if not cp.exists():
            raise FileNotFoundError(f"Checkpoint not found: {cp}")

    vocab = json.loads(args.vocab.read_text(encoding="utf-8"))
    apply_clean = not args.no_clean
    use_tta = not args.no_tta
    ban_ids: Optional[List[int]] = None
    if args.mask_cjk:
        ban_ids = [
            int(idx)
            for tok, idx in vocab.items()
            if tok == "<UNK>" or any(ord(c) > 127 and c != "√" for c in tok)
        ]
    ckpt_label = " + ".join(cp.name for cp in ckpt_paths) if len(ckpt_paths) > 1 else str(ckpt_paths[0])
    print(f"Loading Keras model(s): {ckpt_label} (beam_size={args.beam_size}, len_pen={args.length_penalty}, tta={use_tta}, clean={apply_clean})")
    models = [keras.saving.load_model(cp) for cp in ckpt_paths]

    # 1. Single image CLI mode
    if args.image is not None:
        if not args.image.exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        _, prep_u8 = preprocess_image(args.image, apply_clean=apply_clean)
        views = make_tta_views(prep_u8, use_tta=use_tta)
        pred = beam_search_decode(
            models, views, vocab, beam_size=args.beam_size, length_penalty=args.length_penalty, ban_ids=ban_ids
        )
        print(f"Prediction: {pred}")
        if args.output is not None:
            ext = args.image.suffix.lower().replace(".", "")
            ext = "jpeg" if ext == "jpg" else ext
            raw_src = f"data:image/{ext};base64," + base64.b64encode(args.image.read_bytes()).decode("utf-8")
            card, _ = _make_card(args.image.name, raw_src, prep_u8, pred, gt=None)
            args.output.write_text(
                _build_dashboard_html(ckpt_label, args.beam_size, apply_clean, [card], 0, 1, has_gt=False),
                encoding="utf-8",
            )
            print(f"Saved dashboard -> {args.output}")
        return

    out_path = args.output or (ROOT / "review_dashboard.html")
    results_jsonl = out_path.with_suffix(".jsonl") if args.output is not None else (ROOT / "eval_results.jsonl")
    cards: List[str] = []
    eval_rows: List[dict] = []
    exact_matches = 0
    evaluated = 0
    has_gt = False

    # 2. Held-out test shard evaluation mode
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
                proc_u8 = clean_photo_rgb(raw_u8) if apply_clean else raw_u8
                prep_u8 = resize_pad_rgb(proc_u8, 128, 512)
                views = make_tta_views(prep_u8, use_tta=use_tta)
                pred = beam_search_decode(
                    models, views, vocab, beam_size=args.beam_size, length_penalty=args.length_penalty, ban_ids=ban_ids
                )
                gt = records[idx_global]["label"]

                raw_src = encode_png_data_uri(raw_u8)
                card, ok = _make_card(f"test_{idx_global:05d}", raw_src, prep_u8, pred, gt)
                if len(cards) < 100:
                    cards.append(card)
                eval_rows.append({"name": f"test_{idx_global:05d}", "pred": pred, "gt": gt, "exact": bool(ok)})
                exact_matches += int(ok)
                evaluated += 1
                idx_global += 1
                if evaluated % 25 == 0:
                    print(f"Evaluated {evaluated}/{limit} (EM={exact_matches / evaluated:.1%})")
    else:
        # 3. Folder of real photos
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
            print(f"Evaluating {rec['image']}...")
            _, prep_u8 = preprocess_image(img_path, apply_clean=apply_clean)
            views = make_tta_views(prep_u8, use_tta=use_tta)
            pred = beam_search_decode(
                models, views, vocab, beam_size=args.beam_size, length_penalty=args.length_penalty, ban_ids=ban_ids
            )
            gt = rec.get("label")
            ext = img_path.suffix.lower().replace(".", "")
            ext = "jpeg" if ext == "jpg" else ext
            raw_src = f"data:image/{ext};base64," + base64.b64encode(img_path.read_bytes()).decode("utf-8")
            card, ok = _make_card(rec["image"], raw_src, prep_u8, pred, gt)
            cards.append(card)
            if gt is not None:
                eval_rows.append({"name": rec["image"], "pred": pred, "gt": gt, "exact": bool(ok)})
            exact_matches += int(ok)
            evaluated += 1

    out_path.write_text(
        _build_dashboard_html(ckpt_label, args.beam_size, apply_clean, cards, exact_matches, evaluated, has_gt),
        encoding="utf-8",
    )
    if eval_rows:
        results_jsonl.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in eval_rows) + "\n",
            encoding="utf-8",
        )
        print(f"Saved all {len(eval_rows)} labeled results -> {results_jsonl}")
    pct = (exact_matches / evaluated * 100.0) if evaluated else 0.0
    print(f"Completed! -> {out_path}" + (f" ({exact_matches}/{evaluated} = {pct:.1f}%)" if has_gt else f" ({evaluated} photos)"))
    if not args.no_open:
        webbrowser.open("file://" + os.path.realpath(out_path))


if __name__ == "__main__":
    main()
