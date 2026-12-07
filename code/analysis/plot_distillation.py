"""Figure for the poster's central panel: DeepLOB as the baseline, then the students distilled from it.

Left: the teachers on their own (DeepLOB from scratch, DeepLOB pre-trained on 16 other stocks then fine-tuned,
LightGBM). Right: each student trained alone, distilled from DeepLOB, and distilled from DeepLOB + LightGBM.
Test-day accuracy (Dec 12), mean of 3 seeds, whiskers min-max; each group labelled with size and latency.

    python code/analysis/plot_distillation.py            -> results/distillation.png
    POSTER=1 python code/analysis/plot_distillation.py   -> poster/figures/distillation.png
"""
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
R = REPO / "results"
POSTER = bool(os.environ.get("POSTER"))
AQUA, AQUA2, ORANGE, GREY, VIOLET, INK, MUTED = "#1baf7a", "#7fd3b3", "#eb6834", "#a3a29c", "#6250d6", "#0b0b0b", "#52514e"


def acc(runs):
    a = np.array([r["acc"] if "acc" in r else r["test"]["acc"] for r in runs])
    return a.mean(), a.min(), a.max()


def main():
    d = json.loads((R / "distill/metrics.json").read_text())["variants"]
    dr = json.loads((R / "distill_raw/metrics.json").read_text())
    pre = json.loads((R / "pretrain/metrics.json").read_text())["finetune"]
    lg = json.loads((R / "learning_curve/event.json").read_text())["3"]["lgbm"]["acc"]
    dl = json.loads((R / "deeplob_itch/metrics.json").read_text())["test"]["acc"]
    cl = json.loads((R / "runtime/c_latency.json").read_text())

    # (group, label, (mean, lo, hi), colour)
    bars = [("T", "DeepLOB\n(from scratch)", (dl, dl, dl), AQUA),
            ("T", "DeepLOB\npre-trained +\nfine-tuned", (pre["test"]["acc"],) * 3, AQUA2),
            ("T", "LightGBM\n(trees)", (lg, lg, lg), ORANGE),
            ("M", "trained\nalone", acc(d["direct"]["runs"]), GREY),
            ("M", "distilled\nfrom DeepLOB", acc(d["kd_deeplob_a0.5"]["runs"]), AQUA),
            ("M", "distilled from\nDeepLOB +\nLightGBM", acc(d["kd_ens_a0.5"]["runs"]), VIOLET),
            ("C", "trained\nalone", acc(dr["raw_conv_direct"]["runs"]), GREY),
            ("C", "distilled\nfrom DeepLOB", acc(dr["raw_conv_kd_deeplob"]["runs"]), AQUA),
            ("C", "distilled from\nDeepLOB +\nLightGBM", acc(dr["raw_conv_kd_ens"]["runs"]), VIOLET)]
    gap = {"T": 0.0, "M": 0.8, "C": 1.6}
    xs = [i + gap[g] for i, (g, *_) in enumerate(bars)]

    fig, ax = plt.subplots(figsize=(13, 3.35) if POSTER else (13, 4.6), dpi=200)
    for x, (g, lab, (m, lo, hi), col) in zip(xs, bars):
        ax.bar(x, m, 0.78, color=col, zorder=2, edgecolor="white", linewidth=0.6)
        if hi > lo:
            ax.errorbar(x, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, lw=0.8, capsize=2.5, zorder=3)
        ax.text(x, hi + 0.00022, f"{m:.4f}", ha="center", va="bottom", fontsize=8, color=INK,
                fontweight="bold" if (g == "C" and col == VIOLET) else "normal")
    ax.axhline(dl, color=AQUA, lw=1.2, ls="--", zorder=1)
    ax.text(xs[2] + 0.9, dl + 0.0002, "DeepLOB's accuracy", color=AQUA, fontsize=8, ha="center", va="bottom")
    ax.set_xticks(xs, [b[1] for b in bars], fontsize=7.6)
    ax.set_ylim(0.652, 0.6675)
    ax.set_xlim(xs[0] - 0.6, xs[-1] + 0.6)
    ax.set_ylabel("Test accuracy (Dec 12)", color=MUTED, fontsize=9)
    heads = [("T", "TEACHERS — big or slow", "DeepLOB 61.6k params, 1,764 µs · LightGBM 27 µs"),
             ("M", "STUDENT 1: feature MLP", f"4.7k params, {cl['mlp']['p50_ns'] / 1e3:.1f} µs · reads 34 hand-made features"),
             ("C", "STUDENT 2: mini-DeepLOB", f"8.4k params, {cl['raw_conv']['p50_ns'] / 1e3:.1f} µs · also reads the raw order book")]
    trans = ax.get_xaxis_transform()
    for g, title, sub in heads:
        gx = [x for x, b in zip(xs, bars) if b[0] == g]
        cx = (gx[0] + gx[-1]) / 2
        ax.text(cx, 1.13, title, transform=trans, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(cx, 1.04, sub, transform=trans, ha="center", va="bottom", fontsize=7.6, color=MUTED)
        ax.plot([gx[0] - 0.4, gx[-1] + 0.4], [1.025, 1.025], transform=trans, color=MUTED, lw=0.8, clip_on=False)
    ax.yaxis.grid(True, color="#e4e3df", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", labelsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    out = REPO / "poster/figures/distillation.png" if POSTER else R / "distillation.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
