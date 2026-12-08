"""Figure for results/distill_advanced.md: (a) which inputs matter (permutation importance, validation day),
(b) super weights (zero the k largest vs k random weights), (c) distillation gain over labels-only training in the
binary and the 3-class task (same rows, horizon and teacher), by method.

    python code/analysis/plot_distill_advanced.py   -> results/distill_advanced/distill_advanced.png
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
BLUE, YELLOW, INK, MUTED = "#2a78d6", "#eda100", "#0b0b0b", "#52514e"
NICE = {"qi1": "queue imbalance, level 1", "ofi_10ms": "order flow, 10 ms", "spread": "spread",
        "tfi_100ms": "trade flow, 100 ms", "last_move": "last mid move", "ret_10ms": "return, 10 ms",
        "since_move": "time since move", "raw window (all)": "raw book window (all)", "raw level 1": "raw window: level 1",
        "ret_100ms": "return, 100 ms", "ofi_ev10": "order flow, 10 events", "upd_10ms": "updates, 10 ms"}


def main():
    r = json.loads((REPO / "results/distill_advanced/metrics.json").read_text())
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.4), dpi=200, gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    # (a)
    pm, pc = r["weights/mlp"]["permutation"], r["weights/raw_conv"]["permutation"]
    keys = sorted(set(pm) | set(pc), key=lambda k: -max(pm.get(k, {}).get("acc_drop", 0), pc.get(k, {}).get("acc_drop", 0)))[:10]
    y = np.arange(len(keys))[::-1]
    ax[0].barh(y + 0.2, [100 * pm.get(k, {}).get("acc_drop", 0) for k in keys], 0.38, color=BLUE, label="Feature MLP")
    ax[0].barh(y - 0.2, [100 * pc.get(k, {}).get("acc_drop", 0) for k in keys], 0.38, color=YELLOW, label="Mini-DeepLOB")
    ax[0].set_yticks(y, [NICE.get(k, k) for k in keys], fontsize=8)
    ax[0].set_xlabel("accuracy drop when the input is shuffled (points)", fontsize=8.5, color=MUTED)
    ax[0].set_title("(a) what the students use", loc="left", fontsize=10)
    ax[0].legend(frameon=False, fontsize=8, loc="lower right")
    # (b)
    for arch, col, name in (("mlp", BLUE, "Feature MLP"), ("raw_conv", YELLOW, "Mini-DeepLOB")):
        c = r[f"weights/{arch}"]["super_weights"]["curve"]
        ks = [int(k) for k in c]
        ax[1].plot(ks, [100 * c[str(k)]["top_acc"] for k in ks], "-o", color=col, ms=3.5, label=f"{name}: largest k")
        ax[1].plot(ks, [100 * c[str(k)]["rand_acc"] for k in ks], "--", color=col, lw=1, label=f"{name}: random k")
    ax[1].set_xscale("log")
    ax[1].set_xlabel("weights set to zero, k (of 4.5k / 8.3k)", fontsize=8.5, color=MUTED)
    ax[1].set_ylabel("validation accuracy (%)", fontsize=8.5, color=MUTED)
    ax[1].set_title("(b) a few weights carry the accuracy", loc="left", fontsize=10)
    ax[1].legend(frameon=False, fontsize=7)
    # (c)
    meth = [("kd_tau1", "KD, τ=1"), ("kd_tau2", "KD, τ=2"), ("kd_tau4", "KD, τ=4"), ("logit", "logit matching")]
    x = np.arange(len(meth))
    for j, (arch, task, col, hatch, lab) in enumerate((("mlp", "binary", BLUE, "", "Feature MLP, binary"),
                                                      ("mlp", "3class", BLUE, "//", "Feature MLP, 3-class"),
                                                      ("raw_conv", "binary", YELLOW, "", "Mini-DeepLOB, binary"),
                                                      ("raw_conv", "3class", YELLOW, "//", "Mini-DeepLOB, 3-class"))):
        base = r[f"three_class/{arch}/{task}/direct"]["test_acc"]
        v = [100 * (r[f"three_class/{arch}/{task}/{m}"]["test_acc"] - base) for m, _ in meth]
        ax[2].bar(x + (j - 1.5) * 0.2, v, 0.19, color=col, hatch=hatch, edgecolor="white" if not hatch else INK,
                  lw=0.4, label=lab)
    ax[2].set_xticks(x, [m for _, m in meth], fontsize=8)
    ax[2].axhline(0, color=MUTED, lw=0.8)
    ax[2].set_ylabel("test accuracy gain over labels only (points)", fontsize=8.5, color=MUTED)
    ax[2].set_title("(c) distillation gain: binary vs 3-class", loc="left", fontsize=10)
    ax[2].legend(frameon=False, fontsize=7, loc="upper left")
    for a in ax:
        a.tick_params(labelsize=8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    out = REPO / "results/distill_advanced/distill_advanced.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
