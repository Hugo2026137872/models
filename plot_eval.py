"""Plot token accuracy distribution (X=accuracy %, Y=count) and sorted failure curve."""

import argparse
import html
import json
from pathlib import Path
import re
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
TOKEN_PATTERN = re.compile(r"\\[a-zA-Z]+|\\[^\s]|[^\s]")
CARD_PATTERN = re.compile(
    r'<div class="card">.*?<b>([^<]+)</b>.*?badge-(?:success|danger)">[^<]+</span>.*?'
    r'class="raw-latex">(.*?)</div>.*?class="raw-latex"[^>]*>(.*?)</div>',
    re.S,
)


def edit_distance(a: List[str], b: List[str]) -> int:
    m, n = len(a), len(b)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        for j in range(1, n + 1):
            cur = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev
            else:
                dp[j] = 1 + min(prev, dp[j], dp[j - 1])
            prev = cur
    return dp[n]


def token_accuracy_pct(pred: str, gt: str) -> float:
    pred_toks = TOKEN_PATTERN.findall(pred)
    gt_toks = TOKEN_PATTERN.findall(gt)
    denom = max(len(pred_toks), len(gt_toks), 1)
    return (1.0 - edit_distance(pred_toks, gt_toks) / denom) * 100.0


def load_rows(input_path: Path) -> List[Tuple[str, float, str, str]]:
    if input_path.suffix.lower() == ".jsonl":
        rows = []
        for line in input_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            gt = rec.get("gt")
            if gt is None:
                continue
            pred = rec["pred"]
            rows.append((rec["name"], token_accuracy_pct(pred, gt), pred, gt))
        return rows

    text = input_path.read_text(encoding="utf-8")
    matches = CARD_PATTERN.findall(text)
    return [
        (name, token_accuracy_pct(html.unescape(p), html.unescape(g)), html.unescape(p), html.unescape(g))
        for name, p, g in matches
    ]


def main() -> None:
    default_in = ROOT / "eval_results.jsonl" if (ROOT / "eval_results.jsonl").exists() else (ROOT / "review_dashboard.html")
    parser = argparse.ArgumentParser(description="Plot token accuracy histogram and sorted curve.")
    parser.add_argument("--input", type=Path, default=default_in)
    parser.add_argument("--output", type=Path, default=ROOT / "eval_token_accuracy.png")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Evaluation file not found: {args.input}")

    rows = load_rows(args.input)
    if not rows:
        raise ValueError(f"No labeled predictions found in {args.input}")

    rows.sort(key=lambda r: r[1])  # sort ascending: worst -> 100%
    accs = np.array([r[1] for r in rows], dtype=np.float32)
    n = len(accs)

    mean_acc = float(accs.mean())
    med_acc = float(np.median(accs))
    exact_cnt = int((accs >= 99.999).sum())
    ge90_cnt = int((accs >= 90.0).sum())
    ge80_cnt = int((accs >= 80.0).sum())

    print(f"Loaded {n} labeled predictions from {args.input.name}")
    print(f"  Mean token accuracy  : {mean_acc:.2f}%")
    print(f"  Median token accuracy: {med_acc:.2f}%")
    print(f"  Exact match (100%)   : {exact_cnt}/{n} ({exact_cnt / n:.1%})")
    print(f"  >= 90% token acc     : {ge90_cnt}/{n} ({ge90_cnt / n:.1%})")
    print(f"  >= 80% token acc     : {ge80_cnt}/{n} ({ge80_cnt / n:.1%})")

    # 1% integer bins from 0% to 100% (100% strictly reserved for exact matches)
    bin_counts = np.zeros(101, dtype=np.int32)
    for a in accs:
        b = 100 if a >= 99.999 else min(99, max(0, int(round(float(a)))))
        bin_counts[b] += 1

    bin_colors = []
    for p in range(101):
        if p == 100:
            bin_colors.append("#2ca02c")
        elif p >= 90:
            bin_colors.append("#74c476")
        elif p >= 80:
            bin_colors.append("#ff9f1c")
        elif p >= 70:
            bin_colors.append("#fd8d3c")
        else:
            bin_colors.append("#d62728")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 8.8), gridspec_kw={"height_ratios": [1.6, 1.3]})
    fig.suptitle(
        f"Prediction Token Accuracy Distribution ({args.input.name} | N={n})",
        fontsize=14,
        fontweight="bold",
    )

    xs_bins = np.arange(101)
    bars = ax1.bar(xs_bins, bin_counts, color=bin_colors, width=0.85, edgecolor="none")
    ax1.set_xticks(np.arange(0, 101, 5))
    ax1.set_xticklabels([f"{p}%" for p in range(0, 101, 5)], fontsize=9)
    ax1.set_xticks(xs_bins, minor=True)
    ax1.set_xlim(-1.0, 101.0)
    ax1.set_xlabel("Token Accuracy (1% steps, 0% -> 100%)")
    ax1.set_ylabel("Number of Predictions")
    ax1.set_title("How Many Predictions Fall at Each 1% Token Accuracy Level", fontsize=11, fontweight="bold")
    max_cnt = int(bin_counts.max())
    ax1.set_ylim(0, max_cnt * 1.18 + 1)
    ax1.grid(axis="y", linestyle="--", alpha=0.45)

    for p, (bar, cnt) in enumerate(zip(bars, bin_counts)):
        if cnt > 0 and (p == 100 or cnt >= max(2, int(max_cnt * 0.03))):
            ax1.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + max_cnt * 0.015 + 0.2,
                str(cnt),
                ha="center",
                va="bottom",
                fontsize=7.5 if p < 100 else 9.5,
                fontweight="bold",
            )

    stats_text = (
        f"N = {n}\n"
        f"Mean = {mean_acc:.1f}%\n"
        f"Median = {med_acc:.1f}%\n"
        f"100% Exact = {exact_cnt}/{n} ({exact_cnt / n:.1%})\n"
        f">=90% = {ge90_cnt}/{n} ({ge90_cnt / n:.1%})\n"
        f">=80% = {ge80_cnt}/{n} ({ge80_cnt / n:.1%})"
    )
    ax1.text(
        0.015,
        0.95,
        stats_text,
        transform=ax1.transAxes,
        va="top",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="#444", alpha=0.92),
    )

    # Bottom panel: all N predictions sorted ascending by accuracy
    xs_sorted = np.arange(1, n + 1)
    pt_colors = ["#2ca02c" if a >= 99.999 else ("#ff9f1c" if a >= 85.0 else "#d62728") for a in accs]
    ax2.bar(xs_sorted, accs, color=pt_colors, width=0.9, edgecolor="none")
    ax2.axhline(mean_acc, color="#1f77b4", linestyle="--", linewidth=1.6, label=f"Mean: {mean_acc:.1f}%")
    ax2.axhline(med_acc, color="#9467bd", linestyle=":", linewidth=1.6, label=f"Median: {med_acc:.1f}%")
    ax2.set_xlim(0.2, n + 0.8)
    ax2.set_ylim(0, 108)
    ax2.set_xlabel("Predictions Sorted by Accuracy (1 = Worst -> N = Best)")
    ax2.set_ylabel("Token Accuracy (%)")
    ax2.set_title("Sorted Failure Curve (Worst to Best)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.45)
    ax2.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(args.output, dpi=150)
    print(f"Saved graph -> {args.output}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
