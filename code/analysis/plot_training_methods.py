"""Figure: every distillation / fine-tuning method, test-day accuracy (mean of 3 seeds, whiskers min-max).

(a) Teacher x student: no teacher, DeepLOB, LightGBM (cross-fitted), DeepLOB+LightGBM average (alpha 0.5),
    for the small MLP (features only), the raw MLP and the tiny conv (features + raw book window).
(b) Fine-tuning DeepLOB: from scratch, pre-trained on 16 other stocks (zero-shot), pre-trained + fine-tuned,
    on the test day and the untouched out-of-sample days.

    python code/analysis/plot_training_methods.py            -> results/training_methods.png
    POSTER=1 python code/analysis/plot_training_methods.py   -> poster/figures/training_methods.png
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
GREY, AQUA, ORANGE, VIOLET, INK, MUTED = "#a3a29c", "#1baf7a", "#eb6834", "#6250d6", "#0b0b0b", "#52514e"


def stats(runs):
    a = np.array([r["acc"] if "acc" in r else r["test"]["acc"] for r in runs])
    return a.mean(), a.min(), a.max()


def main():
    d = json.loads((R / "distill/metrics.json").read_text())["variants"]
    dr = json.loads((R / "distill_raw/metrics.json").read_text())
    pre = json.loads((R / "pretrain/metrics.json").read_text())
    oos = json.loads((R / "oos/metrics.json").read_text())["models"]
    lgbm_acc = json.loads((R / "learning_curve/event.json").read_text())["3"]["lgbm"]["acc"]
    dl_acc = json.loads((R / "deeplob_itch/metrics.json").read_text())["test"]["acc"]

    students = ["Feature MLP 4.7k\n(features only)", "Raw MLP 17k\n(features + raw book)", "Mini-DeepLOB 8.4k\n(features + raw book)"]
    teachers = [("none", GREY), ("DeepLOB", AQUA), ("LightGBM", ORANGE), ("average", VIOLET)]
    rows = {0: [d["direct"]["runs"], d["kd_deeplob_a0.5"]["runs"], d["kd_lgbm_a0.5"]["runs"], d["kd_ens_a0.5"]["runs"]],
            1: [dr[f"raw_mlp_{v}"]["runs"] for v in ("direct", "kd_deeplob", "kd_lgbm", "kd_ens")],
            2: [dr[f"raw_conv_{v}"]["runs"] for v in ("direct", "kd_deeplob", "kd_lgbm", "kd_ens")]}

    fig, axes = plt.subplots(1, 2, figsize=(13, 3.3) if POSTER else (13, 4.8), dpi=200,
                             gridspec_kw=dict(width_ratios=[2.3, 1]))
    ax = axes[0]
    w = 0.2
    for j, (tname, col) in enumerate(teachers):
        xs, ms, lo, hi = [], [], [], []
        for i in range(3):
            m, a, b = stats(rows[i][j])
            xs.append(i + (j - 1.5) * (w + 0.015)); ms.append(m); lo.append(m - a); hi.append(b - m)
        ax.bar(xs, ms, w, color=col, label="no teacher" if tname == "none" else f"teacher: {tname}", zorder=2)
        ax.errorbar(xs, ms, yerr=[lo, hi], fmt="none", ecolor=INK, lw=0.8, capsize=2, zorder=3)
        for x, m, h in zip(xs, ms, hi):
            ax.text(x, m + h + 0.00025, f"{m:.4f}"[1:], ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.axhline(lgbm_acc, color=ORANGE, lw=1, ls="--", zorder=1)
    ax.axhline(dl_acc, color=AQUA, lw=1, ls=":", zorder=1)
    ax.text(-0.47, dl_acc + 0.00025, f"DeepLOB itself {dl_acc:.4f}", ha="left", va="bottom", fontsize=7, color=AQUA)
    ax.text(-0.47, lgbm_acc - 0.00025, f"LightGBM itself {lgbm_acc:.4f}", ha="left", va="top", fontsize=7, color=ORANGE)
    ax.set_xticks(range(3), students, fontsize=8.5)
    ax.set_ylim(0.652, 0.6695)
    ax.set_ylabel("Test accuracy (Dec 12)", color=MUTED)
    ax.set_title("(a) Soft-label distillation: teacher x student (α = 0.5, 3 seeds)", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.0))
    ax.set_xlim(-0.5, 2.5)

    ax = axes[1]
    f = pre["finetune"]
    labels = ["from scratch", "pre-trained on\n16 other stocks\n(zero-shot)", "pre-trained +\nfine-tuned"]
    test = [f["scratch_test"]["acc"], f["zero_shot_test"]["acc"], f["test"]["acc"]]
    oo = [oos["deeplob"]["all"]["acc"], np.nan, oos["deeplob_ft"]["all"]["acc"]]
    x = np.arange(3)
    ax.bar(x - 0.18, test, 0.34, color=AQUA, label="test day", zorder=2)
    ax.bar(x + 0.18, oo, 0.34, color="#8fd9bd", label="untouched days", zorder=2)
    for xi, v in zip(x - 0.18, test):
        ax.text(xi, v + 0.0006, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    for xi, v in zip(x + 0.18, oo):
        if not np.isnan(v):
            ax.text(xi, v + 0.0006, f"{v:.3f}", ha="center", fontsize=7, color=INK)
    ax.set_xticks(x, labels, fontsize=7.8)
    ax.set_ylim(0.635, 0.6685)
    ax.set_title("(b) Fine-tuning DeepLOB after pre-training", loc="left", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    for a in axes:
        a.yaxis.grid(True, color="#e4e3df", lw=0.8, zorder=0)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    out = REPO / "poster/figures/training_methods.png" if POSTER else R / "training_methods.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
