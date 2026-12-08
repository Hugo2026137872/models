"""Keras 3 training pipeline for HME100K full-RGB (DenseNet121 + 2D PE + Transformer)."""

import argparse
from collections import Counter, OrderedDict
import json
import math
import os
from pathlib import Path
import re
import shutil
import threading
import time
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KERAS_HOME", str(ROOT / ".keras_home"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import keras
import numpy as np
import torch

from augmentations import RealPhotoRGBAugmentor
from logging_utils import tee_output
from model import (
    HME100KModel,
    MaskedSparseCategoricalCrossentropy,
    MaskedTokenAccuracy,
    TeacherForcedExactMatch,
)

DEFAULT_DATA_DIR = ROOT / "data" / "hme100k"
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

PAD_ID = 0
UNK_ID = 1
BOS_ID = 2
EOS_ID = 3
MAX_LENGTH = 192
DEFAULT_SHARD_SIZE = 250
SEED = 42

TOKEN_PATTERN = re.compile(r"\\[a-zA-Z]+|\\[^\s]|[^\s]")


def tokenize_latex(formula: str) -> List[str]:
    return TOKEN_PATTERN.findall(formula)


def load_vocab(vocab_path: Path) -> Dict[str, int]:
    if not vocab_path.exists():
        raise FileNotFoundError(f"Vocabulary not found: {vocab_path}")
    with vocab_path.open("r", encoding="utf-8") as f:
        return {k: int(v) for k, v in json.load(f).items()}


def load_records(split: str, data_dir: Path) -> List[dict]:
    path = Path(data_dir) / f"{split}_labels.jsonl"
    if not path.exists():
        raise FileNotFoundError(f"Labels file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    print(f"{split} ({Path(data_dir).name}): {len(records):,} labels loaded")
    return records


def log_unk_rate(split: str, records: List[dict], vocab: Dict[str, int]) -> None:
    total = 0
    unks = 0
    unk_counts: Counter[str] = Counter()
    for rec in records:
        formula = rec.get("normalizedLabel", rec.get("label", ""))
        for tok in tokenize_latex(formula):
            total += 1
            if tok not in vocab:
                unks += 1
                unk_counts[tok] += 1
    pct = (unks / total * 100.0) if total else 0.0
    top = ", ".join(f"{t!r}:{c}" for t, c in unk_counts.most_common(5))
    print(f"  {split} <UNK>: {unks:,}/{total:,} ({pct:.3f}%)" + (f" | top: {top}" if top else ""))


def encode_record(record: dict, vocab: Dict[str, int], max_length: int = MAX_LENGTH) -> Tuple[List[int], List[int]]:
    formula = record.get("normalizedLabel", record.get("label", ""))
    raw_tokens = tokenize_latex(formula)
    token_ids = [vocab.get(tok, UNK_ID) for tok in raw_tokens][: max_length - 1]
    return [BOS_ID] + token_ids, token_ids + [EOS_ID]


class ShardSource:
    """Represents one sharded dataset split with an optional RGB image augmentor."""

    def __init__(self, data_dir: Path, split: str, shard_size: int = DEFAULT_SHARD_SIZE, augmentor=None) -> None:
        self.data_dir = Path(data_dir)
        self.split = split
        self.shard_size = shard_size
        self.augmentor = augmentor
        self.records = load_records(split, self.data_dir)
        self.paths = sorted(self.data_dir.glob(f"{split}_shard_*.npz"))
        expected = (len(self.records) + shard_size - 1) // shard_size
        if len(self.paths) != expected:
            raise ValueError(f"{split}: found {len(self.paths)} shards, expected {expected} (shard_size={shard_size})")

        self.offsets: List[int] = []
        self.counts: List[int] = []
        offset = 0
        for _ in self.paths:
            cnt = min(shard_size, len(self.records) - offset)
            self.offsets.append(offset)
            self.counts.append(cnt)
            offset += cnt


class ShardedKerasDataset(keras.utils.PyDataset):
    """Keras PyDataset yielding full-RGB batches from a ShardSource with LRU shard caching."""

    def __init__(
        self,
        source: ShardSource,
        vocab: Dict[str, int],
        fraction: float = 1.0,
        batch_size: int = 64,
        shuffle: bool = True,
        max_batches: Optional[int] = None,
        seed: int = SEED,
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.source = source
        self.vocab = vocab
        self.fraction = fraction
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.max_batches = max_batches
        self.seed = seed
        self.epoch = 0
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._batches: List[List[Tuple[int, int]]] = []
        self.on_epoch_end()

    def _load_shard(self, shard_idx: int) -> np.ndarray:
        with self._cache_lock:
            if shard_idx in self._cache:
                self._cache.move_to_end(shard_idx)
                return self._cache[shard_idx]
        with np.load(self.source.paths[shard_idx], allow_pickle=False) as d:
            imgs = np.asarray(d["images"], dtype=np.uint8)
        with self._cache_lock:
            self._cache[shard_idx] = imgs
            if len(self._cache) > 8:
                self._cache.popitem(last=False)
        return imgs

    def on_epoch_end(self) -> None:
        rng = np.random.default_rng(self.seed + self.epoch)
        shard_ids = np.arange(len(self.source.paths))
        if self.shuffle:
            rng.shuffle(shard_ids)
        n_shards = max(1, int(math.ceil(len(shard_ids) * self.fraction)))

        batches: List[List[Tuple[int, int]]] = []
        pending: List[Tuple[int, int]] = []
        for s_id in shard_ids[:n_shards]:
            shard_idx = int(s_id)
            count = self.source.counts[shard_idx]
            local_ids = np.arange(count)
            if self.shuffle:
                rng.shuffle(local_ids)
            for loc in local_ids:
                pending.append((shard_idx, int(loc)))
                if len(pending) >= self.batch_size:
                    batches.append(pending)
                    pending = []
                    if self.max_batches is not None and len(batches) >= self.max_batches:
                        self._batches = batches
                        self.epoch += 1
                        return

        if pending and (self.max_batches is None or len(batches) < self.max_batches):
            batches.append(pending)

        self._batches = batches
        self.epoch += 1

    def __len__(self) -> int:
        return len(self._batches)

    def __getitem__(self, idx: int):
        items = self._batches[idx]
        imgs = np.empty((len(items), 128, 512, 3), dtype=np.float32)

        enc_pairs = [
            encode_record(self.source.records[self.source.offsets[shard_idx] + local_idx], self.vocab)
            for shard_idx, local_idx in items
        ]
        raw_max = max(len(d) for d, _ in enc_pairs)
        batch_len = min(MAX_LENGTH, ((raw_max + 15) // 16) * 16)
        decs = np.full((len(items), batch_len), PAD_ID, dtype=np.int32)
        tgts = np.full((len(items), batch_len), PAD_ID, dtype=np.int32)

        for b_i, ((shard_idx, local_idx), (dec, tgt)) in enumerate(zip(items, enc_pairs)):
            shard_imgs = self._load_shard(shard_idx)
            img_u8 = shard_imgs[local_idx]
            if self.source.augmentor is not None:
                img_u8 = self.source.augmentor(img_u8)
            imgs[b_i] = img_u8.astype(np.float32)
            decs[b_i, : len(dec)] = dec
            tgts[b_i, : len(tgt)] = tgt

        return {"images": imgs, "decoder_ids": decs}, tgts


class WarmupCallback(keras.callbacks.Callback):
    """Linearly ramps learning rate from 0.1 * target_lr to target_lr over warmup_epochs."""

    def __init__(self, target_lr: float, warmup_epochs: int = 3) -> None:
        super().__init__()
        self.target_lr = float(target_lr)
        self.warmup_epochs = int(warmup_epochs)

    def on_epoch_begin(self, epoch: int, logs=None):
        if self.warmup_epochs <= 0 or epoch >= self.warmup_epochs:
            return
        new_lr = self.target_lr * (0.1 + 0.9 * (epoch + 1) / self.warmup_epochs)
        self.model.optimizer.learning_rate.assign(new_lr)


class TrainingLogAndCheckpointCallback(keras.callbacks.Callback):
    """Logs epoch metrics in parse_logs.py format and saves .keras checkpoints."""

    def __init__(
        self,
        total_epochs: int,
        best_path: Path,
        latest_path: Path,
        state_path: Path,
        initial_best_em: float = float("-inf"),
        dry_run: bool = False,
        patience: int = 20,
    ) -> None:
        super().__init__()
        self.total_epochs = total_epochs
        self.best_path = best_path
        self.latest_path = latest_path
        self.state_path = state_path
        self.best_em = initial_best_em
        self.dry_run = dry_run
        self.patience = patience
        self.no_improve = 0

    def on_epoch_end(self, epoch: int, logs=None):
        logs = logs or {}
        ep_num = epoch + 1
        train_loss = float(logs.get("loss", 0.0))
        val_loss = float(logs.get("val_loss", 0.0))
        val_acc = float(logs.get("val_token_acc", 0.0))
        val_em = float(logs.get("val_tf_em", 0.0))
        lr = float(keras.ops.convert_to_numpy(self.model.optimizer.learning_rate))

        print(
            f"\nEpoch {ep_num:03d}/{self.total_epochs}"
            f" | train loss: {train_loss:.4f}"
            f" | val loss: {val_loss:.4f}"
            f" | token accuracy: {val_acc:.2%}"
            f" | teacher-forced exact match: {val_em:.2%}"
            f" | lr={lr:.1e}"
        )

        if self.dry_run:
            print("Dry run completed successfully (checkpoints not saved).")
            return

        if val_em > self.best_em:
            self.best_em = val_em
            self.no_improve = 0
            self.model.save(self.best_path)
            print(f"Saved best checkpoint: {self.best_path} (EM={self.best_em:.2%})")
        else:
            self.no_improve += 1
            print(f"No Val EM improvement: {self.no_improve}/{self.patience}")

        self.model.save(self.latest_path)
        self.state_path.write_text(
            json.dumps({"epoch": ep_num, "best_em": self.best_em}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved latest checkpoint: {self.latest_path}")

        if self.no_improve >= self.patience:
            print(f"Early stopping triggered at epoch {ep_num}.")
            self.model.stop_training = True

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def transfer_weights_from_checkpoint(new_model: HME100KModel, ckpt_path: Path) -> None:
    """Copy all trainable weights from a trained checkpoint (e.g. 16x32) into new_model (e.g. 16x64)."""
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Warm-start checkpoint not found: {ckpt_path}")

    print(f"Loading warm-start weights from: {ckpt_path}")
    old_model = keras.saving.load_model(ckpt_path)

    dummy_img = np.zeros((1, 128, 512, 3), dtype=np.float32)
    dummy_dec = np.zeros((1, 8), dtype=np.int32)
    _ = old_model({"images": dummy_img, "decoder_ids": dummy_dec}, training=False)
    _ = new_model({"images": dummy_img, "decoder_ids": dummy_dec}, training=False)

    layer_pairs = [
        ("backbone", old_model.backbone, new_model.backbone),
        ("proj_conv", old_model.proj_conv, new_model.proj_conv),
        ("proj_norm", old_model.proj_norm, new_model.proj_norm),
        ("token_embedding", old_model.token_embedding, new_model.token_embedding),
        ("pos_embedding", old_model.pos_embedding, new_model.pos_embedding),
        ("final_norm", old_model.final_norm, new_model.final_norm),
        ("classifier", old_model.classifier, new_model.classifier),
    ]
    for i, (ob, nb) in enumerate(zip(old_model.encoder_blocks, new_model.encoder_blocks)):
        layer_pairs.append((f"encoder_block_{i}", ob, nb))
    for i, (ob, nb) in enumerate(zip(old_model.decoder_blocks, new_model.decoder_blocks)):
        layer_pairs.append((f"decoder_block_{i}", ob, nb))

    transferred = 0
    for name, src_layer, dst_layer in layer_pairs:
        src_w = src_layer.get_weights()
        dst_w = dst_layer.get_weights()
        if len(src_w) != len(dst_w):
            raise ValueError(f"Weight count mismatch in {name}: {len(src_w)} vs {len(dst_w)}")
        for j, (sw, dw) in enumerate(zip(src_w, dst_w)):
            if sw.shape != dw.shape:
                raise ValueError(f"Shape mismatch in {name}[{j}]: {sw.shape} vs {dw.shape}")
        dst_layer.set_weights(src_w)
        transferred += len(src_w)

    del old_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"Transferred {transferred} weight tensors into feat_width={new_model.feat_width} model.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Keras 3 RGB DenseNet-Transformer on HME100K.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--fresh", action="store_true", help="Start fresh training.")
    mode.add_argument("--resume", type=Path, nargs="?", const=CHECKPOINT_DIR / "latest.keras", help="Resume from .keras checkpoint.")
    mode.add_argument("--warm-start", type=Path, nargs="?", const=CHECKPOINT_DIR / "best.keras", help="Warm-start a new model (e.g. --feat-width 64) from an existing .keras checkpoint.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--train-fraction", type=float, default=1.0)
    parser.add_argument("--clean-prob", type=float, default=0.5, help="Probability of applying clean_photo_rgb during training.")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--warmup-epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4, help="Background data loader worker threads.")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--feat-width", type=int, default=32, choices=[32, 64], help="Encoded feature map width (32=default, 64=high-res 16x64).")
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--no-pretrained", action="store_true", help="Do not load ImageNet weights for DenseNet121.")
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--log-file", type=Path, default=ROOT / "output.txt")
    parser.add_argument("--no-log", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run 2 train + 2 val batches and exit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.device == "cpu":
        torch.cuda.is_available = lambda: False
        keras.mixed_precision.set_global_policy("float32")
    elif torch.cuda.is_available():
        policy = "mixed_bfloat16" if torch.cuda.is_bf16_supported() else "mixed_float16"
        keras.mixed_precision.set_global_policy(policy)

    log_target = None if args.no_log else args.log_file
    header = f"keras_train fresh={args.fresh} resume={args.resume} warm_start={args.warm_start} feat_width={args.feat_width} clean_prob={args.clean_prob} dry_run={args.dry_run}"
    with tee_output(log_target, header=header):
        _run(args)


def _run(args: argparse.Namespace) -> None:
    keras.utils.set_random_seed(SEED)
    vocab = load_vocab(CHECKPOINT_DIR / "vocabulary.json")

    meta_path = args.data_dir / "meta.json"
    shard_size = DEFAULT_SHARD_SIZE
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        shard_size = int(meta.get("shard_size", DEFAULT_SHARD_SIZE))

    print("=" * 64)
    print("Keras 3 Image-to-LaTeX RGB (DenseNet121 + 2D PE + Transformer)")
    print("=" * 64)
    print(f"Backend: {keras.backend.backend()} | Policy: {keras.mixed_precision.global_policy().name}")
    print(f"CUDA available: {torch.cuda.is_available()} | Batch size: {args.batch_size} | LR: {args.lr}")
    print(f"Vocabulary size: {len(vocab)} | Data dir: {args.data_dir} | Shard size: {shard_size}")

    max_batches = 2 if args.dry_run else None
    train_aug = RealPhotoRGBAugmentor(clean_prob=args.clean_prob)
    train_src = ShardSource(args.data_dir, "train", shard_size=shard_size, augmentor=train_aug)
    val_src = ShardSource(args.data_dir, "valid", shard_size=shard_size, augmentor=None)

    log_unk_rate("train", train_src.records, vocab)
    log_unk_rate("valid", val_src.records, vocab)

    train_ds = ShardedKerasDataset(
        train_src,
        vocab,
        fraction=args.train_fraction,
        batch_size=args.batch_size,
        shuffle=True,
        max_batches=max_batches,
        workers=args.workers,
        use_multiprocessing=False,
        max_queue_size=8,
    )
    val_ds = ShardedKerasDataset(
        val_src,
        vocab,
        fraction=1.0,
        batch_size=args.batch_size,
        shuffle=False,
        max_batches=max_batches,
        workers=args.workers,
        use_multiprocessing=False,
        max_queue_size=8,
    )

    state_path = CHECKPOINT_DIR / "train_state.json"
    initial_epoch = 0
    initial_best_em = float("-inf")

    if args.resume is not None:
        if not args.resume.exists():
            raise FileNotFoundError(f"Checkpoint not found: {args.resume}")
        print(f"Loading Keras checkpoint: {args.resume}")
        model = keras.saving.load_model(args.resume)
        if state_path.exists():
            state = json.loads(state_path.read_text(encoding="utf-8"))
            initial_epoch = int(state.get("epoch", 0))
            initial_best_em = float(state.get("best_em", float("-inf")))
        print(f"Resuming from epoch {initial_epoch + 1} (best EM: {initial_best_em:.2%})")
        warmup_epochs = 0
    else:
        model = HME100KModel(
            vocab_size=len(vocab),
            hidden_dim=args.hidden_dim,
            max_length=MAX_LENGTH,
            num_heads=8,
            encoder_layers=2,
            decoder_layers=4,
            dropout=0.15,
            pretrained_backbone=not args.no_pretrained and args.warm_start is None,
            pad_id=PAD_ID,
            feat_width=args.feat_width,
        )
        if args.warm_start is not None:
            if not args.dry_run:
                best_ckpt = CHECKPOINT_DIR / "best.keras"
                backup_ckpt = CHECKPOINT_DIR / "best_16x32_backup.keras"
                if best_ckpt.exists() and not backup_ckpt.exists():
                    shutil.copy2(best_ckpt, backup_ckpt)
                    print(f"Backed up baseline checkpoint -> {backup_ckpt}")
            transfer_weights_from_checkpoint(model, args.warm_start)

        optimizer = keras.optimizers.AdamW(
            learning_rate=args.lr,
            weight_decay=1e-4,
            clipnorm=1.0,
        )
        model.compile(
            optimizer=optimizer,
            loss=MaskedSparseCategoricalCrossentropy(label_smoothing=args.label_smoothing, pad_id=PAD_ID),
            metrics=[
                MaskedTokenAccuracy(pad_id=PAD_ID, name="token_acc"),
                TeacherForcedExactMatch(pad_id=PAD_ID, name="tf_em"),
            ],
        )
        warmup_epochs = args.warmup_epochs

    # Build weights cleanly for summary
    dummy_img = np.zeros((1, 128, 512, 3), dtype=np.float32)
    dummy_dec = np.zeros((1, MAX_LENGTH), dtype=np.int32)
    _ = model({"images": dummy_img, "decoder_ids": dummy_dec}, training=False)
    print(f"Total parameters: {model.count_params():,}")

    callbacks = [
        WarmupCallback(target_lr=args.lr, warmup_epochs=warmup_epochs),
        TrainingLogAndCheckpointCallback(
            total_epochs=args.epochs,
            best_path=CHECKPOINT_DIR / "best.keras",
            latest_path=CHECKPOINT_DIR / "latest.keras",
            state_path=state_path,
            initial_best_em=initial_best_em,
            dry_run=args.dry_run,
            patience=20,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_tf_em",
            mode="max",
            factor=0.5,
            patience=6,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    total_epochs = initial_epoch + 1 if args.dry_run else args.epochs
    started = time.perf_counter()
    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=total_epochs,
        initial_epoch=initial_epoch,
        callbacks=callbacks,
        verbose=1,
    )
    elapsed = time.perf_counter() - started
    print(f"Finished in {elapsed / 60:.2f} minutes.")


if __name__ == "__main__":
    main()
