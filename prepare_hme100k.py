"""Download HME100K from Hugging Face, create disjoint train/valid/test RGB shards, and build vocab."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
from typing import Dict, Iterable, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
HF_CACHE = ROOT / "data" / "hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE))
os.environ.setdefault("HF_DATASETS_CACHE", str(HF_CACHE / "datasets"))

from datasets import load_dataset
import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

from augmentations import resize_pad_rgb

TOKEN_PATTERN = re.compile(r"\\[a-zA-Z]+|\\[^\s]|[^\s]")
RESERVED_TOKENS = {"<PAD>": 0, "<UNK>": 1, "<BOS>": 2, "<EOS>": 3}
SEED = 42


def tokenize_latex(formula: str) -> List[str]:
    return TOKEN_PATTERN.findall(formula)


def detect_columns(ds_split) -> Tuple[str, str]:
    sample = ds_split[0]
    img_candidates = ["image", "img", "picture", "photo"]
    lbl_candidates = ["label", "latex", "text", "formula", "gt", "caption", "expression"]

    img_col = next((c for c in img_candidates if c in sample), None)
    if img_col is None:
        img_col = next((k for k, v in sample.items() if isinstance(v, Image.Image)), None)

    lbl_col = next((c for c in lbl_candidates if c in sample), None)
    if lbl_col is None:
        lbl_col = next((k for k, v in sample.items() if isinstance(v, str)), None)

    if img_col is None or lbl_col is None:
        raise ValueError(f"Could not detect image/label columns from keys: {list(sample.keys())}")
    return img_col, lbl_col


def build_vocabulary(labels: Iterable[str], min_freq: int = 2) -> Dict[str, int]:
    counts: Counter[str] = Counter()
    for formula in labels:
        counts.update(tokenize_latex(formula))

    vocab = dict(RESERVED_TOKENS)
    tokens = sorted(tok for tok, cnt in counts.items() if cnt >= min_freq and tok not in vocab)
    for tok in tokens:
        vocab[tok] = len(vocab)
    return vocab


def report_unk_rate(split_name: str, labels: Iterable[str], vocab: Dict[str, int]) -> None:
    total = 0
    unks = 0
    unk_counts: Counter[str] = Counter()
    for formula in labels:
        for tok in tokenize_latex(formula):
            total += 1
            if tok not in vocab:
                unks += 1
                unk_counts[tok] += 1
    rate = (unks / total * 100.0) if total else 0.0
    top_str = ", ".join(f"{tok!r}:{cnt}" for tok, cnt in unk_counts.most_common(8))
    print(f"  {split_name:5s} <UNK> rate: {unks:,}/{total:,} ({rate:.3f}%)" + (f" | top: {top_str}" if top_str else ""))


def write_split_shards(
    split_name: str,
    ds_split,
    indices: List[int],
    img_col: str,
    lbl_col: str,
    out_dir: Path,
    shard_size: int,
    target_h: int = 128,
    target_w: int = 512,
) -> int:
    # Remove any stale shards for this split
    for old_shard in out_dir.glob(f"{split_name}_shard_*.npz"):
        old_shard.unlink()

    labels_path = out_dir / f"{split_name}_labels.jsonl"
    shard_idx = 0
    buf_imgs: List[np.ndarray] = []
    written = 0

    with labels_path.open("w", encoding="utf-8") as lbl_f:
        for idx in tqdm(indices, desc=f"Sharding {split_name}", unit="img"):
            row = ds_split[int(idx)]
            raw_img = row[img_col]
            if not isinstance(raw_img, Image.Image):
                raw_img = Image.open(raw_img)
            rgb_img = ImageOps.exif_transpose(raw_img).convert("RGB")
            arr = resize_pad_rgb(np.asarray(rgb_img, dtype=np.uint8), target_h=target_h, target_w=target_w)

            label = str(row[lbl_col]).strip()
            lbl_f.write(json.dumps({"label": label}, ensure_ascii=False) + "\n")

            buf_imgs.append(arr)
            written += 1

            if len(buf_imgs) >= shard_size:
                shard_path = out_dir / f"{split_name}_shard_{shard_idx:04d}.npz"
                np.savez_compressed(shard_path, images=np.stack(buf_imgs, axis=0))
                buf_imgs.clear()
                shard_idx += 1

        if buf_imgs:
            shard_path = out_dir / f"{split_name}_shard_{shard_idx:04d}.npz"
            np.savez_compressed(shard_path, images=np.stack(buf_imgs, axis=0))
            buf_imgs.clear()

    print(f"Wrote {written:,} {split_name} samples across {(written + shard_size - 1) // shard_size} shards.")
    return written


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and prepare HME100K RGB shards + vocabulary.")
    parser.add_argument("--repo", type=str, default="SoyVitou/Latex-Math-HME100K")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "hme100k")
    parser.add_argument("--vocab-path", type=Path, default=ROOT / "checkpoints" / "vocabulary.json")
    parser.add_argument("--val-size", type=int, default=3000)
    parser.add_argument("--test-size", type=int, default=5000, help="Fallback test size if source dataset has no 'test' split.")
    parser.add_argument("--shard-size", type=int, default=250)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None, help="Optional max samples per source split for smoke tests.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.vocab_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset '{args.repo}' (cache: {HF_CACHE})...")
    ds = load_dataset(args.repo)
    if "train" not in ds:
        raise ValueError(f"Expected 'train' split in {args.repo}, found: {list(ds.keys())}")

    train_full = ds["train"]
    img_col, lbl_col = detect_columns(train_full)
    print(f"Detected columns -> image: '{img_col}', label: '{lbl_col}'")
    print(f"Available splits: { {k: len(v) for k, v in ds.items()} }")

    n_total_train = len(train_full) if args.limit is None else min(args.limit, len(train_full))
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_total_train).tolist()

    val_size = min(args.val_size, max(1, n_total_train // 5))
    valid_indices = perm[:val_size]
    if "test" in ds:
        train_indices = perm[val_size:]
        test_ds = ds["test"]
        n_test = len(test_ds) if args.limit is None else min(args.limit, len(test_ds))
        test_indices = list(range(n_test))
        print(f"Disjoint split -> train: {len(train_indices):,}, valid: {len(valid_indices):,}, test: {len(test_indices):,} (official)")
    else:
        test_size = min(args.test_size, max(1, (n_total_train - val_size) // 5))
        test_indices = perm[val_size : val_size + test_size]
        train_indices = perm[val_size + test_size :]
        test_ds = train_full
        print(f"Disjoint split from single source -> train: {len(train_indices):,}, valid: {len(valid_indices):,}, test: {len(test_indices):,}")

    # Build vocabulary strictly from train split (no valid/test leakage)
    train_labels = [str(train_full[i][lbl_col]).strip() for i in train_indices]
    valid_labels = [str(train_full[i][lbl_col]).strip() for i in valid_indices]
    test_labels = [str(test_ds[i][lbl_col]).strip() for i in test_indices]
    vocab = build_vocabulary(train_labels, min_freq=args.min_freq)
    args.vocab_path.write_text(json.dumps(vocab, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved fresh vocabulary ({len(vocab)} tokens, min_freq={args.min_freq}) -> {args.vocab_path}")

    report_unk_rate("train", train_labels, vocab)
    report_unk_rate("valid", valid_labels, vocab)
    report_unk_rate("test", test_labels, vocab)

    counts = {
        "train": write_split_shards("train", train_full, train_indices, img_col, lbl_col, args.out_dir, args.shard_size),
        "valid": write_split_shards("valid", train_full, valid_indices, img_col, lbl_col, args.out_dir, args.shard_size),
        "test": write_split_shards("test", test_ds, test_indices, img_col, lbl_col, args.out_dir, args.shard_size),
    }

    meta = {
        "repo": args.repo,
        "shard_size": args.shard_size,
        "target_h": 128,
        "target_w": 512,
        "channels": 3,
        "splits": counts,
        "vocab_size": len(vocab),
    }
    meta_path = args.out_dir / "meta.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved metadata -> {meta_path}")


if __name__ == "__main__":
    main()
