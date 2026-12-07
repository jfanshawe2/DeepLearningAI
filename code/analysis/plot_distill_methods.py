"""Figure: each distillation method's gain over standard distillation, for both students.

Reads results/distill_methods/metrics.json. Variants with a hyper-parameter use the one with the lowest validation
loss (temperature tau = 4 for both students, FitNets beta = 0.1). Bars: test day (mean of 3 seeds, whiskers min-max);
dots: untouched days. The tree row compares a 15-leaf LightGBM trained on soft labels with the same trees on labels.

    python code/analysis/plot_distill_methods.py            -> results/distill_methods/methods_gain.png
    POSTER=1 python code/analysis/plot_distill_methods.py   -> poster/figures/distill_methods.png
"""
import json
import os
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
POSTER = bool(os.environ.get("POSTER"))
BLUE, YELLOW, INK, MUTED = "#2a78d6", "#eda100", "#0b0b0b", "#52514e"


def main():
    r = json.loads((REPO / "results/distill_methods/metrics.json").read_text())

    def best(prefix):
        c = {k: v for k, v in r.items() if k.startswith(prefix)}
        return min(c.values(), key=lambda v: v["val_loss"]) if c else None

    rows = [("Temperature (τ chosen on val.)", "kd_tau"), ("Logit matching", "logit"), ("Born-again (2nd gen.)", "born_again"),
            ("FitNets: copy DeepLOB's features", "fitnets"), ("Teacher-labelled extra data", "extra_data")]
    studs = [("mlp", "Feature MLP", BLUE), ("raw_conv", "Mini-DeepLOB", YELLOW)]
    fig, ax = plt.subplots(figsize=(6.6, 3.75) if POSTER else (8, 4.4), dpi=200)
    y0 = np.arange(len(rows) + 1)[::-1]
    h = 0.36
    for j, (arch, name, col) in enumerate(studs):
        base = r[f"{arch}/kd_tau1"]
        for i, (lab, pre) in enumerate(rows):
            v = best(f"{arch}/{pre}")
            if v is None:
                continue
            y = y0[i] + (h / 2 if j == 0 else -h / 2)
            d = 100 * (v["test_acc"] - base["test_acc"])
            ax.barh(y, d, h * 0.95, color=col, label=name if i == 0 else None, zorder=2)
            ax.errorbar(d, y, xerr=[[100 * (v["test_acc"] - v["test_min"])], [100 * (v["test_max"] - v["test_acc"])]],
                        fmt="none", ecolor=MUTED, lw=0.8, capsize=2, zorder=3)
            ax.scatter(100 * (v["oos_acc"] - base["oos_acc"]), y, s=16, facecolor="white", edgecolor=INK, zorder=4,
                       label="untouched days" if (i == 0 and j == 0) else None)
    t = {k.split("/")[1]: v for k, v in r.items() if k.startswith("tree15/")}
    y = y0[len(rows)]
    d = 100 * (t["soft_ens"]["test_acc"] - t["hard"]["test_acc"])
    ax.barh(y, d, h * 0.95, color="#a3a29c", zorder=2)
    ax.scatter(100 * (t["soft_ens"]["oos_acc"] - t["hard"]["oos_acc"]), y, s=16, facecolor="white", edgecolor=INK, zorder=4)
    ax.set_yticks(y0, [lab for lab, _ in rows] + ["Distil into small trees"], fontsize=8)
    ax.axvline(0, color=MUTED, lw=0.9)
    ax.set_xlabel("Accuracy gain over standard distillation (points)", fontsize=8.5, color=MUTED)
    ax.tick_params(axis="x", labelsize=8)
    ax.xaxis.grid(True, color="#e4e3df", lw=0.8, zorder=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    fig.tight_layout()
    out = REPO / "poster/figures/distill_methods.png" if POSTER else REPO / "results/distill_methods/methods_gain.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
