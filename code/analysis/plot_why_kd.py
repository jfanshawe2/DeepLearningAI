"""Poster figure: distillation gain over labels-only training, binary vs 3-class (same rows, horizon and teacher).

    python code/analysis/plot_why_kd.py   -> poster/figures/why_kd.png
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BLUE, YELLOW, INK, MUTED = "#2a78d6", "#eda100", "#0b0b0b", "#52514e"


def main():
    r = json.loads((REPO / "results/distill_advanced/metrics.json").read_text())
    meth = [("kd_tau1", "KD, τ = 1"), ("kd_tau4", "KD, τ = 4"), ("logit", "logit matching")]
    fig, ax = plt.subplots(figsize=(6.6, 2.35), dpi=200)
    x = np.arange(len(meth))
    for j, (arch, task, col, hatch, lab) in enumerate((("mlp", "binary", BLUE, "", "Feature MLP, up/down"),
                                                      ("mlp", "3class", BLUE, "///", "Feature MLP, down/flat/up"),
                                                      ("raw_conv", "binary", YELLOW, "", "Mini-DeepLOB, up/down"),
                                                      ("raw_conv", "3class", YELLOW, "///", "Mini-DeepLOB, down/flat/up"))):
        base = r[f"three_class/{arch}/{task}/direct"]["test_acc"]
        v = [100 * (r[f"three_class/{arch}/{task}/{m}"]["test_acc"] - base) for m, _ in meth]
        ax.bar(x + (j - 1.5) * 0.2, v, 0.19, color=col, hatch=hatch, edgecolor=INK if hatch else "white", lw=0.4, label=lab)
    ax.set_xticks(x, [m for _, m in meth], fontsize=8)
    ax.axhline(0, color=MUTED, lw=0.8)
    ax.set_ylabel("gain over labels only (pts)", fontsize=7.5, color=MUTED)
    ax.tick_params(labelsize=7.5)
    ax.yaxis.grid(True, color="#e4e3df", lw=0.8, zorder=0)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=6.8, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.18))
    ax.set_ylim(0, 0.85)
    fig.tight_layout()
    out = REPO / "poster/figures/why_kd.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
