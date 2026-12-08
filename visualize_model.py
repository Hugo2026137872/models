"""Visualize HME100KModel architecture with exact tensor shapes and live parameter counts."""

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("KERAS_BACKEND", "torch")
os.environ.setdefault("KERAS_HOME", str(ROOT / ".keras_home"))

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import torch

# Keep visualization CPU-only so it never competes with active GPU training
torch.cuda.is_available = lambda: False

from model import HME100KModel


def count_params(obj) -> int:
    if isinstance(obj, (list, tuple)):
        return sum(x.count_params() for x in obj)
    return obj.count_params()


def draw_box(ax, x, y, w, h, title, subtitle, fc, ec, title_size=10, sub_size=8.3):
    box = patches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc,
        edgecolor=ec,
        linewidth=1.8,
        zorder=3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2,
        y + h * 0.64,
        title,
        ha="center",
        va="center",
        fontsize=title_size,
        fontweight="bold",
        color="#1d2430",
        zorder=4,
    )
    if subtitle:
        ax.text(
            x + w / 2,
            y + h * 0.30,
            subtitle,
            ha="center",
            va="center",
            fontsize=sub_size,
            color="#374151",
            zorder=4,
        )


def draw_arrow(ax, x0, y0, x1, y1, label=None, color="#4b5563", rad=0.0, lw=1.8):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops=dict(
            arrowstyle="-|>,head_width=0.35,head_length=0.55",
            color=color,
            lw=lw,
            connectionstyle=f"arc3,rad={rad}",
        ),
        zorder=2,
    )
    if label:
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        ax.text(
            mx,
            my,
            label,
            ha="center",
            va="center",
            fontsize=8,
            fontweight="bold",
            color=color,
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.9),
            zorder=5,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Render HME100KModel architecture diagram.")
    parser.add_argument("--feat-width", type=int, default=64, choices=[32, 64])
    parser.add_argument("--vocab", type=Path, default=ROOT / "checkpoints" / "vocabulary.json")
    parser.add_argument("--output", type=Path, default=ROOT / "model_architecture.png")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    vocab_size = 195
    if args.vocab.exists():
        vocab_size = len(json.loads(args.vocab.read_text(encoding="utf-8")))

    m = HME100KModel(
        vocab_size=vocab_size,
        hidden_dim=256,
        max_length=192,
        num_heads=8,
        encoder_layers=2,
        decoder_layers=4,
        dropout=0.15,
        pretrained_backbone=False,
        feat_width=args.feat_width,
    )
    _ = m(
        {
            "images": np.zeros((1, 128, 512, 3), dtype=np.float32),
            "decoder_ids": np.zeros((1, 16), dtype=np.int32),
        },
        training=False,
    )

    p_backbone = count_params(m.backbone)
    p_proj = count_params(m.proj_conv) + count_params(m.proj_norm)
    p_pe2d = count_params(m.pos_encoding_2d)
    p_enc = count_params(m.encoder_blocks)
    p_emb = count_params(m.token_embedding) + count_params(m.pos_embedding)
    p_dec = count_params(m.decoder_blocks)
    p_head = count_params(m.final_norm) + count_params(m.classifier)
    p_total = m.count_params()
    p_train = sum(int(np.prod(w.shape)) for w in m.trainable_weights)
    p_nontrain = sum(int(np.prod(w.shape)) for w in m.non_trainable_weights)

    seq_tokens = 16 * args.feat_width
    stride_str = "(1, 2)" if args.feat_width == 32 else "(1, 1)"

    fig, ax = plt.subplots(figsize=(14.5, 9.2))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    fig.suptitle(
        f"HME100KModel Architecture (16 x {args.feat_width} Visual Grid | {p_total:,} Params)",
        fontsize=15,
        fontweight="bold",
        y=0.97,
    )

    # Column headers
    ax.text(0.24, 0.925, "VISION ENCODER (Image -> 2D Memory)", ha="center", fontsize=11.5, fontweight="bold", color="#1e3a8a")
    ax.text(0.75, 0.925, "LATEX DECODER (Autoregressive)", ha="center", fontsize=11.5, fontweight="bold", color="#065f46")

    # Left column: Vision Encoder (bottom-up or top-down flow: top-down)
    lx, lw, bh = 0.06, 0.36, 0.085
    draw_box(
        ax, lx, 0.80, lw, bh,
        "Input RGB Photo",
        "(B, 128, 512, 3)  ->  ImageNet Normalize",
        "#eff6ff", "#3b82f6",
    )
    draw_box(
        ax, lx, 0.66, lw, bh,
        "DenseNet121 Backbone (conv3_block12_concat)",
        f"Output: (B, 16, 64, 512)  |  {p_backbone:,} params",
        "#dbeafe", "#2563eb",
    )
    draw_box(
        ax, lx, 0.52, lw, bh,
        f"Conv2D(256, 3x3, stride={stride_str}) + LayerNorm",
        f"Output: (B, 16, {args.feat_width}, 256)  |  {p_proj:,} params",
        "#e0e7ff", "#4f46e5",
    )
    draw_box(
        ax, lx, 0.38, lw, bh,
        f"PositionalEncoding2D (16 x {args.feat_width} Grid)",
        f"Flatten -> (B, {seq_tokens}, 256)  |  {p_pe2d:,} fixed params",
        "#ede9fe", "#7c3aed",
    )
    draw_box(
        ax, lx, 0.24, lw, bh,
        "2x TransformerEncoderBlock (8 heads, FFN 1024)",
        f"Visual Memory: (B, {seq_tokens}, 256)  |  {p_enc:,} params",
        "#f3e8ff", "#9333ea",
    )

    draw_arrow(ax, 0.24, 0.80, 0.24, 0.745)
    draw_arrow(ax, 0.24, 0.66, 0.24, 0.605)
    draw_arrow(ax, 0.24, 0.52, 0.24, 0.465)
    draw_arrow(ax, 0.24, 0.38, 0.24, 0.325)

    # Right column: Decoder
    rx, rw = 0.57, 0.36
    draw_box(
        ax, rx, 0.80, rw, bh,
        "Decoder Input Token IDs",
        "(B, L)  [<BOS>, t1, t2, ...]  (max_len=192)",
        "#ecfdf5", "#10b981",
    )
    draw_box(
        ax, rx, 0.66, rw, bh,
        f"Token Embedding ({vocab_size}) + Pos Embedding (192)",
        f"Output: (B, L, 256) + Dropout(0.15)  |  {p_emb:,} params",
        "#d1fae5", "#059669",
    )
    draw_box(
        ax, rx, 0.46, rw, 0.115,
        "4x TransformerDecoderBlock (8 heads, FFN 1024)",
        f"Causal Self-Attn + Cross-Attn to {seq_tokens} visual tokens\n{p_dec:,} params",
        "#fef3c7", "#d97706",
    )
    draw_box(
        ax, rx, 0.30, rw, bh,
        f"Final LayerNorm + Linear Classifier ({vocab_size})",
        f"Logits: (B, L, {vocab_size})  |  {p_head:,} params",
        "#ffedd5", "#ea580c",
    )
    draw_box(
        ax, rx, 0.15, rw, bh,
        "Beam Search + 3-View TTA (predict.py)",
        "Avg log-probs over (0, -1.5, +1.5 deg) -> LaTeX",
        "#fee2e2", "#dc2626",
    )

    draw_arrow(ax, 0.75, 0.80, 0.75, 0.745)
    draw_arrow(ax, 0.75, 0.66, 0.75, 0.575)
    draw_arrow(ax, 0.75, 0.46, 0.75, 0.385)
    draw_arrow(ax, 0.75, 0.30, 0.75, 0.235)

    # Cross-attention connection from Visual Memory to Decoder
    draw_arrow(
        ax,
        lx + lw,
        0.285,
        rx,
        0.515,
        label=f"Cross-Attention\n(B, {seq_tokens}, 256)",
        color="#7c3aed",
        rad=-0.15,
        lw=2.2,
    )

    # Parameter summary box at bottom-left
    summary = (
        f"Parameter Breakdown (vocab={vocab_size}, hidden_dim=256, heads=8):\n"
        f"  • DenseNet121 Backbone : {p_backbone:>10,}\n"
        f"  • Projection + 2D PE   : {p_proj + p_pe2d:>10,}\n"
        f"  • Transformer Encoder  : {p_enc:>10,}\n"
        f"  • Embeddings + Decoder : {p_emb + p_dec:>10,}\n"
        f"  • Classifier Head      : {p_head:>10,}\n"
        f"  ─────────────────────────────────\n"
        f"  Total: {p_total:,}  (Trainable: {p_train:,} | Fixed: {p_nontrain:,})"
    )
    ax.text(
        0.06,
        0.04,
        summary,
        ha="left",
        va="bottom",
        fontsize=8.5,
        family="monospace",
        color="#111827",
        bbox=dict(boxstyle="round,pad=0.45", fc="#f8fafc", ec="#94a3b8", linewidth=1.3),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(args.output, dpi=160)
    print(f"Saved architecture diagram -> {args.output} ({p_total:,} params, feat_width={args.feat_width})")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
