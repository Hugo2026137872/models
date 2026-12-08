"""LoRA fine-tuning of Qwen2.5-VL-3B-Instruct on HME100K full-RGB paper & whiteboard shards."""

import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

QWEN_DIR = Path(__file__).resolve().parent
ROOT = QWEN_DIR.parent
sys.path.insert(0, str(ROOT))

HF_CACHE = ROOT / "data" / "hf_cache"
HF_CACHE.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("HF_HOME", str(HF_CACHE))

import numpy as np
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration, get_cosine_schedule_with_warmup

from augmentations import RealPhotoRGBAugmentor
from logging_utils import tee_output

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_DATA_DIR = ROOT / "data" / "hme100k"
CHECKPOINT_DIR = QWEN_DIR / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

PROMPT = "Transcribe this handwritten mathematical equation into exact LaTeX. Output only the LaTeX formula."
SEED = 42


class HME100KShardDataset(Dataset):
    """Random-access PyTorch Dataset over HME100K compressed RGB shards."""

    def __init__(
        self,
        data_dir: Path,
        split: str,
        shard_size: int = 250,
        fraction: float = 1.0,
        max_samples: Optional[int] = None,
        augmentor=None,
        seed: int = SEED,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.shard_size = shard_size
        self.augmentor = augmentor
        labels_path = self.data_dir / f"{split}_labels.jsonl"
        self.records = [json.loads(l) for l in labels_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        self.paths = sorted(self.data_dir.glob(f"{split}_shard_*.npz"))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()

        all_indices = list(range(len(self.records)))
        if fraction < 1.0:
            rng = random.Random(seed)
            rng.shuffle(all_indices)
            all_indices = all_indices[: max(1, int(len(all_indices) * fraction))]
        if max_samples is not None:
            all_indices = all_indices[:max_samples]
        self.indices = all_indices

    def _load_shard(self, shard_idx: int) -> np.ndarray:
        if shard_idx in self._cache:
            self._cache.move_to_end(shard_idx)
            return self._cache[shard_idx]
        with np.load(self.paths[shard_idx], allow_pickle=False) as d:
            imgs = np.asarray(d["images"], dtype=np.uint8)
        self._cache[shard_idx] = imgs
        if len(self._cache) > 16:
            self._cache.popitem(last=False)
        return imgs

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[Image.Image, str]:
        global_idx = self.indices[idx]
        shard_idx = global_idx // self.shard_size
        local_idx = global_idx % self.shard_size
        img_u8 = self._load_shard(shard_idx)[local_idx]
        if self.augmentor is not None:
            img_u8 = self.augmentor(img_u8)
        pil_img = Image.fromarray(img_u8, mode="RGB")
        label = str(self.records[global_idx]["label"]).strip()
        return pil_img, label


def build_collate_fn(processor):
    assistant_marker = processor.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    pad_id = processor.tokenizer.pad_token_id
    marker_len = len(assistant_marker)

    def collate_fn(batch: List[Tuple[Image.Image, str]]) -> Dict[str, torch.Tensor]:
        texts = []
        images = []
        for pil_img, label in batch:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil_img},
                        {"type": "text", "text": PROMPT},
                    ],
                },
                {
                    "role": "assistant",
                    "content": [{"type": "text", "text": label}],
                },
            ]
            texts.append(processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False))
            images.append(pil_img)

        enc = processor(text=texts, images=images, padding=True, return_tensors="pt")
        input_ids = enc["input_ids"]
        labels = input_ids.clone()
        labels[labels == pad_id] = -100

        # Mask prompt tokens up to and including "<|im_start|>assistant\n"
        for b_i in range(input_ids.size(0)):
            ids_list = input_ids[b_i].tolist()
            start_pos = 0
            for j in range(len(ids_list) - marker_len + 1):
                if ids_list[j : j + marker_len] == assistant_marker:
                    start_pos = j + marker_len
            labels[b_i, :start_pos] = -100

        enc["labels"] = labels
        return enc

    return collate_fn


@torch.no_grad()
def evaluate(model, val_loader: DataLoader, max_steps: Optional[int] = None) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total_toks = 0
    steps = 0

    for batch in val_loader:
        batch = {k: v.to(model.device) for k, v in batch.items()}
        out = model(**batch)
        total_loss += float(out.loss.item())

        logits = out.logits[:, :-1, :]
        targets = batch["labels"][:, 1:]
        mask = targets != -100
        preds = logits.argmax(dim=-1)
        correct += int(((preds == targets) & mask).sum().item())
        total_toks += int(mask.sum().item())

        steps += 1
        if max_steps is not None and steps >= max_steps:
            break

    avg_loss = total_loss / max(steps, 1)
    tok_acc = (correct / max(total_toks, 1)) * 100.0
    return avg_loss, tok_acc


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="LoRA fine-tune Qwen2.5-VL-3B-Instruct on HME100K.")
    parser.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--train-fraction", type=float, default=0.25)
    parser.add_argument("--val-samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--clean-prob", type=float, default=0.25)
    parser.add_argument("--no-aug", action="store_true")
    parser.add_argument("--resume", type=Path, default=None, help="Resume from existing LoRA adapter directory.")
    parser.add_argument("--dry-run", action="store_true", help="Run 2 train + 2 val batches and print peak VRAM.")
    parser.add_argument("--log-file", type=Path, default=QWEN_DIR / "output.txt")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    header = f"qwen_lora epochs={args.epochs} frac={args.train_fraction} bs={args.batch_size}x{args.grad_accum} lr={args.lr} dry_run={args.dry_run}"
    with tee_output(args.log_file, header=header):
        _run(args)


def _run(args: argparse.Namespace) -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for Qwen2.5-VL-3B LoRA fine-tuning.")

    meta_path = args.data_dir / "meta.json"
    shard_size = 250
    if meta_path.exists():
        shard_size = int(json.loads(meta_path.read_text(encoding="utf-8")).get("shard_size", 250))

    print("=" * 64)
    print(f"Qwen2.5-VL-3B LoRA Fine-Tuning ({torch.cuda.get_device_name(0)})")
    print("=" * 64)

    processor = AutoProcessor.from_pretrained(
        args.model_id,
        min_pixels=128 * 256,
        max_pixels=128 * 512,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map="cuda:0",
        use_kernels=False,
    )
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    if args.resume is not None:
        print(f"Resuming LoRA from: {args.resume}")
        model = PeftModel.from_pretrained(model, str(args.resume), is_trainable=True)
    else:
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        )
        model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    aug = None if args.no_aug else RealPhotoRGBAugmentor(clean_prob=args.clean_prob)
    val_ds = HME100KShardDataset(
        args.data_dir,
        "valid",
        shard_size=shard_size,
        fraction=1.0,
        max_samples=args.val_samples,
        augmentor=None,
    )
    collate_fn = build_collate_fn(processor)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn)

    # Estimate total optimizer steps across epochs
    sample_train_len = len(
        HME100KShardDataset(args.data_dir, "train", shard_size=shard_size, fraction=args.train_fraction)
    )
    steps_per_epoch = max(1, math.ceil(sample_train_len / args.batch_size))
    opt_steps_per_epoch = max(1, math.ceil(steps_per_epoch / args.grad_accum))
    total_opt_steps = 2 if args.dry_run else opt_steps_per_epoch * args.epochs
    warmup_steps = max(1, int(0.05 * total_opt_steps))

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01)
    scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_opt_steps)

    best_val_loss = float("inf")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    epochs = 1 if args.dry_run else args.epochs
    for ep in range(1, epochs + 1):
        train_ds = HME100KShardDataset(
            args.data_dir,
            "train",
            shard_size=shard_size,
            fraction=args.train_fraction,
            augmentor=aug,
            seed=SEED + ep,
        )
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        n_batches = 0

        pbar = tqdm(train_loader, desc=f"Epoch {ep}/{epochs}", unit="batch")
        for step_idx, batch in enumerate(pbar, start=1):
            batch = {k: v.to(model.device) for k, v in batch.items()}
            out = model(**batch)
            loss = out.loss / args.grad_accum
            loss.backward()

            running_loss += float(out.loss.item())
            n_batches += 1

            if step_idx % args.grad_accum == 0 or (args.dry_run and step_idx >= 2) or step_idx == len(train_loader):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            pbar.set_postfix(loss=f"{running_loss / n_batches:.4f}", lr=f"{scheduler.get_last_lr()[0]:.1e}")
            if args.dry_run and step_idx >= 2:
                break

        train_loss = running_loss / max(n_batches, 1)
        val_loss, val_tok_acc = evaluate(model, val_loader, max_steps=2 if args.dry_run else None)
        peak_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        print(
            f"Epoch {ep:02d}/{epochs} | train loss: {train_loss:.4f} | val loss: {val_loss:.4f} "
            f"| val token acc: {val_tok_acc:.2f}% | peak VRAM: {peak_gb:.2f} GB"
        )

        if args.dry_run:
            print("Dry run completed successfully (checkpoints not saved).")
            return

        latest_dir = CHECKPOINT_DIR / "latest_lora"
        model.save_pretrained(str(latest_dir))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_dir = CHECKPOINT_DIR / "best_lora"
            model.save_pretrained(str(best_dir))
            print(f"Saved best LoRA adapter -> {best_dir} (val_loss={best_val_loss:.4f})")

    print(f"Finished in {(time.perf_counter() - started) / 60:.2f} minutes.")


if __name__ == "__main__":
    main()
