"""Interactive training dashboard parser for output.txt (Keras) and qwen_lora/output.txt."""

import argparse
from pathlib import Path
import re
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive training log dashboard.")
    parser.add_argument("--log-file", type=Path, default=ROOT / "output.txt")
    parser.add_argument("--qwen", action="store_true", help="Shortcut for --log-file qwen_lora/output.txt")
    return parser.parse_args()


def _format_run_label(header_line: str) -> str:
    if header_line.startswith("# qwen_lora "):
        frac = re.search(r"frac=([\d.]+)", header_line)
        lr = re.search(r"lr=([\d.e-]+)", header_line)
        parts = []
        if frac:
            parts.append(f"frac={frac.group(1)}")
        if lr:
            parts.append(f"lr={lr.group(1)}")
        return " ".join(parts) if parts else "qwen"
    if "warm_start=" in header_line and "warm_start=None" not in header_line:
        fw = re.search(r"feat_width=(\d+)", header_line)
        return f"warm-start (16x{fw.group(1)})" if fw else "warm-start"
    if "resume=" in header_line and "resume=None" not in header_line:
        return "resume"
    return "fresh"


def load_logs(log_path: Path):
    if not log_path.exists():
        raise FileNotFoundError(f"Log file not found: {log_path}")

    lr_pattern = re.compile(r"lr=([\d.e-]+)")
    keras_ep_pat = re.compile(
        r"Epoch \d+/\d+ \| train loss: ([\d.]+) \| val loss: ([\d.]+) \| token accuracy: ([\d.]+)% \| teacher-forced exact match: ([\d.]+)%"
    )
    qwen_ep_pat = re.compile(
        r"Epoch \d+/\d+ \| train loss: ([\d.]+) \| val loss: ([\d.]+) \| val token acc: ([\d.]+)%"
    )
    hme_pattern = re.compile(
        r"HME100K Val \| val loss: ([\d.]+) \| token accuracy: ([\d.]+)% \| teacher-forced exact match: ([\d.]+)%"
    )

    train_losses, val_losses, token_accuracies, exact_matches, learning_rates = [], [], [], [], []
    hme_epochs, hme_val_losses, hme_token_accuracies, hme_exact_matches = [], [], [], []
    run_markers = []

    current_lr = None
    in_dry_run = False
    pending_run_label = None
    is_qwen = False

    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("# keras_train ") or line.startswith("# qwen_lora "):
                if line.startswith("# qwen_lora "):
                    is_qwen = True
                in_dry_run = "dry_run=True" in line
                if not in_dry_run:
                    pending_run_label = _format_run_label(line)
                    lr_h = lr_pattern.search(line)
                    if lr_h:
                        current_lr = float(lr_h.group(1))
                continue
            if in_dry_run:
                continue

            lr_m = lr_pattern.search(line)
            if lr_m:
                current_lr = float(lr_m.group(1))

            ep_k = keras_ep_pat.search(line)
            ep_q = qwen_ep_pat.search(line) if ep_k is None else None
            if ep_k or ep_q:
                if pending_run_label is not None:
                    if len(train_losses) > 0:
                        run_markers.append((len(train_losses) + 1, pending_run_label))
                    pending_run_label = None
                if ep_k:
                    train_losses.append(float(ep_k.group(1)))
                    val_losses.append(float(ep_k.group(2)))
                    token_accuracies.append(float(ep_k.group(3)))
                    exact_matches.append(float(ep_k.group(4)))
                else:
                    is_qwen = True
                    train_losses.append(float(ep_q.group(1)))
                    val_losses.append(float(ep_q.group(2)))
                    token_accuracies.append(float(ep_q.group(3)))
                    exact_matches.append(None)
                learning_rates.append(current_lr)

            hme_m = hme_pattern.search(line)
            if hme_m and train_losses:
                hme_epochs.append(len(train_losses))
                hme_val_losses.append(float(hme_m.group(1)))
                hme_token_accuracies.append(float(hme_m.group(2)))
                hme_exact_matches.append(float(hme_m.group(3)))

    return {
        "is_qwen": is_qwen,
        "train_losses": train_losses,
        "val_losses": val_losses,
        "token_accuracies": token_accuracies,
        "exact_matches": exact_matches,
        "learning_rates": learning_rates,
        "hme_epochs": hme_epochs,
        "hme_val_losses": hme_val_losses,
        "hme_token_accuracies": hme_token_accuracies,
        "hme_exact_matches": hme_exact_matches,
        "run_markers": run_markers,
    }


def main() -> None:
    args = parse_args()
    log_path = (ROOT / "qwen_lora" / "output.txt") if args.qwen else args.log_file
    data = load_logs(log_path)

    train_losses = data["train_losses"]
    val_losses = data["val_losses"]
    token_accuracies = data["token_accuracies"]
    exact_matches = data["exact_matches"]
    learning_rates = data["learning_rates"]
    hme_epochs = data["hme_epochs"]
    hme_val_losses = data["hme_val_losses"]
    hme_token_accuracies = data["hme_token_accuracies"]
    hme_exact_matches = data["hme_exact_matches"]
    run_markers = data["run_markers"]
    is_qwen = data["is_qwen"]

    print(f"Extracted {len(train_losses)} epochs ({len(run_markers)} config changes) from {log_path}.")
    if not train_losses:
        return

    epochs = list(range(1, len(train_losses) + 1))
    max_epoch = epochs[-1]
    hover_series_by_ax = {}

    def register_hover_series(ax, x_vals, y_vals, label, color, fmt):
        valid = [(x, y) for x, y in zip(x_vals, y_vals) if y is not None]
        if not valid:
            return
        xs = [p[0] for p in valid]
        ys = [p[1] for p in valid]
        tags = {}
        for idx, tag in ((ys.index(min(ys)), "Min"), (ys.index(max(ys)), "Max"), (len(ys) - 1, "Last")):
            tags.setdefault(idx, []).append(tag)
        for idx in tags:
            ax.scatter(xs[idx], ys[idx], color=color, s=30, zorder=5)
        hover_series_by_ax.setdefault(ax, []).append(
            {"xs": xs, "ys": ys, "label": label, "color": color, "fmt": fmt, "tags": tags}
        )

    def setup_hover_tooltips(fig, axes):
        tooltips = {}
        for ax in axes:
            ann = ax.annotate(
                "", xy=(0, 0), xytext=(12, 12), textcoords="offset points",
                fontsize=9, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#333333", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#555555", lw=1),
                zorder=20,
            )
            ann.set_visible(False)
            tooltips[ax] = ann

        def on_hover(event):
            changed = False
            for ax, ann in tooltips.items():
                if event.inaxes != ax or event.x is None or event.y is None:
                    if ann.get_visible():
                        ann.set_visible(False)
                        changed = True
                    continue
                best = None
                best_d2 = 25.0 ** 2
                for s in hover_series_by_ax.get(ax, []):
                    pts = ax.transData.transform(list(zip(s["xs"], s["ys"])))
                    d2 = (pts[:, 0] - event.x) ** 2 + (pts[:, 1] - event.y) ** 2
                    idx = int(d2.argmin())
                    if d2[idx] < best_d2:
                        best_d2 = float(d2[idx])
                        best = (s, idx)
                if best is None:
                    if ann.get_visible():
                        ann.set_visible(False)
                        changed = True
                else:
                    s, idx = best
                    x, y = s["xs"][idx], s["ys"][idx]
                    t = s["tags"].get(idx)
                    tag_str = f" [{' / '.join(t)}]" if t else ""
                    ann.xy = (x, y)
                    ann.set_text(f"{s['label']}{tag_str}\nEpoch {x}: {s['fmt'].format(y)}")
                    ann.get_bbox_patch().set_edgecolor(s["color"])
                    ann.set_color(s["color"])
                    ox = -135 if x > sum(ax.get_xlim()) * 0.5 else 12
                    oy = -38 if y > sum(ax.get_ylim()) * 0.5 else 12
                    ann.set_position((ox, oy))
                    ann.set_visible(True)
                    changed = True
            if changed:
                fig.canvas.draw_idle()

        fig.canvas.mpl_connect("motion_notify_event", on_hover)

    has_em = any(e is not None for e in exact_matches)
    if is_qwen and not has_em:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8.5), sharex=True)
        axes = (ax1, ax2)
        fig.suptitle("Qwen2.5-VL-3B LoRA Training Dashboard", fontsize=15, fontweight="bold")
    else:
        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 12), sharex=True)
        axes = (ax1, ax2, ax3)
        fig.suptitle("Keras 3 RGB (DenseNet121 + 2D PE + Transformer) Training Dashboard", fontsize=15, fontweight="bold")

    ax1.plot(epochs, train_losses, label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(epochs, val_losses, label="Val Loss", color="#ff7f0e", linewidth=2)
    if hme_epochs:
        ax1.plot(hme_epochs, hme_val_losses, label="HME100K Val Loss", color="#17becf", linewidth=2, linestyle="--")
    ax1.set_ylabel("Loss")
    ax1.legend(loc="upper right")
    ax1.grid(True, linestyle="--", alpha=0.6)
    register_hover_series(ax1, epochs, train_losses, "Train Loss", "#1f77b4", "{:.4f}")
    register_hover_series(ax1, epochs, val_losses, "Val Loss", "#ff7f0e", "{:.4f}")
    if hme_epochs:
        register_hover_series(ax1, hme_epochs, hme_val_losses, "HME100K Val Loss", "#17becf", "{:.4f}")

    ax2.plot(epochs, token_accuracies, label="Val Token Accuracy (%)", color="#2ca02c", linewidth=2)
    if has_em:
        ax2.plot(epochs, exact_matches, label="Exact Match (%)", color="#d62728", linewidth=2)
    if hme_epochs:
        ax2.plot(hme_epochs, hme_token_accuracies, label="HME100K Token Acc (%)", color="#8c564b", linewidth=2, linestyle="--")
        ax2.plot(hme_epochs, hme_exact_matches, label="HME100K Exact Match (%)", color="#e377c2", linewidth=2, linestyle="--")
    ax2.set_ylabel("Percentage (%)")
    ax2.legend(loc="lower right")
    ax2.grid(True, linestyle="--", alpha=0.6)
    register_hover_series(ax2, epochs, token_accuracies, "Val Token Accuracy", "#2ca02c", "{:.2f}%")
    if has_em:
        register_hover_series(ax2, epochs, exact_matches, "Exact Match", "#d62728", "{:.2f}%")
    if hme_epochs:
        register_hover_series(ax2, hme_epochs, hme_token_accuracies, "HME100K Token Acc", "#8c564b", "{:.2f}%")
        register_hover_series(ax2, hme_epochs, hme_exact_matches, "HME100K Exact Match", "#e377c2", "{:.2f}%")

    if len(axes) == 3:
        ax3.step(epochs, learning_rates, label="Learning Rate", color="#9467bd", linewidth=2, where="post")
        ax3.set_xlabel("Epochs")
        ax3.set_ylabel("LR")
        ax3.legend(loc="upper right")
        ax3.grid(True, linestyle="--", alpha=0.6)
        register_hover_series(ax3, epochs, learning_rates, "Learning Rate", "#9467bd", "{:.1e}")
    else:
        ax2.set_xlabel("Epochs")

    for ep_idx, run_lbl in run_markers:
        x_pos = ep_idx - 0.5
        for ax in axes:
            ax.axvline(x_pos, color="#444444", linestyle=":", linewidth=1.4, alpha=0.85)
        ax1.text(
            x_pos + 0.15,
            0.97,
            run_lbl,
            transform=ax1.get_xaxis_transform(),
            va="top",
            ha="left",
            fontsize=8.5,
            fontweight="bold",
            color="#333333",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#888888", alpha=0.85),
        )

    setup_hover_tooltips(fig, axes)
    plt.xlim(1, max(2, max_epoch + 1))
    plt.tight_layout()
    plt.subplots_adjust(top=0.92)
    plt.show()


if __name__ == "__main__":
    main()
