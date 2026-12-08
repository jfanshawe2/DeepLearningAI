"""Poster figure: market-making PnL with the 2-tick spread rule (front of queue, untouched days, 10 us own latency).

(a) base strategy vs + quote only when spread >= 2 ticks (results/pnl/metrics_ablation.json)
(b) $/day with the rule, paired block-bootstrap 95% CI, each model at its own inference latency
    (results/pnl/bootstrap.json)

    python code/analysis/plot_pnl_rules.py            -> results/pnl/pnl_rules.png
    POSTER=1 python code/analysis/plot_pnl_rules.py   -> poster/figures/pnl_rules.png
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
GREY, BLUE, INK, MUTED, LIGHT = "#a3a29c", "#2a78d6", "#0b0b0b", "#52514e", "#c9c8c2"
COL = {"none": MUTED, "random": LIGHT, "mlp_kd": BLUE, "raw_conv": "#eda100", "lgbm": "#3a9e6e",
       "deeplob_opt": "#e08a85", "deeplob": "#c2413b"}


def main():
    ab = json.loads((REPO / "results/pnl/metrics_ablation.json").read_text())
    bs = json.loads((REPO / "results/pnl/bootstrap.json").read_text())
    lat = bs["latency_ms"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 2.85) if POSTER else (12, 4.2), dpi=200,
                                 gridspec_kw=dict(width_ratios=[1, 1.15]))
    # (a) base vs rule
    ms = ["none", "random", "mlp_kd", "raw_conv", "lgbm", "deeplob"]
    lab = {"none": "no\nmodel", "random": "random\nside", "mlp_kd": "Feature\nMLP", "raw_conv": "Mini-\nDeepLOB",
           "lgbm": "LightGBM", "deeplob": "DeepLOB"}
    x = np.arange(len(ms))
    lo = -17
    for j, (stage, col, name) in enumerate((("base", GREY, "base: always quote"), ("+ 2-tick spread", BLUE, "only quote when spread ≥ 2 ticks"))):
        v = np.array([next(r["pnl_usd_per_day"] for r in ab["oos"]["rows"] if r["model"] == m and r["queue"] == "front"
                           and r["stage"] == stage) for m in ms]) / 1000
        xs = x + (j - 0.5) * 0.38
        a1.bar(xs, np.maximum(v, lo), 0.36, color=col, label=name, zorder=2)
        for xi, vi in zip(xs, v):
            a1.text(xi, max(vi, lo) + (0.3 if vi >= 0 else -0.3), f"{vi:+.1f}", ha="center",
                    va="bottom" if vi >= 0 else "top", fontsize=7)
    a1.set_ylim(lo - 2.5, 10.5)
    a1.axhline(0, color=MUTED, lw=0.8)
    a1.set_xticks(x, [lab[m] for m in ms], fontsize=8)
    a1.set_ylabel("$k per day", fontsize=8.5, color=MUTED)
    a1.set_title("(a) one rule turns the models profitable", loc="left", fontsize=10)
    a1.legend(frameon=False, fontsize=7.5, loc="lower right")
    # (b) bootstrap CI with latency labels
    r = bs["front/all4"]
    order = ["mlp_kd", "raw_conv", "lgbm", "deeplob_opt", "deeplob", "random", "none"]
    nm = {"mlp_kd": "Feature MLP", "raw_conv": "Mini-DeepLOB", "lgbm": "LightGBM", "deeplob_opt": "DeepLOB, ONNX Runtime",
          "deeplob": "DeepLOB, PyTorch", "random": "random side", "none": "no model"}

    def fmt(ms_):
        return "—" if ms_ == 0 else (f"{ms_ * 1000:.1f} µs" if ms_ < 0.01 else f"{ms_ * 1000:.0f} µs" if ms_ < 0.1 else f"{ms_:.2f} ms")
    y = np.arange(len(order))[::-1]
    for yi, m in zip(y, order):
        v = r[m]
        a2.barh(yi, v["mean"] / 1000, 0.6, color=COL[m], zorder=2)
        a2.errorbar(v["mean"] / 1000, yi, xerr=[[(v["mean"] - v["lo"]) / 1000], [(v["hi"] - v["mean"]) / 1000]],
                    fmt="none", ecolor=INK, lw=0.9, capsize=2.5, zorder=3)
    a2.set_yticks(y, [f"{nm[m]}  ({fmt(lat[m])})" if lat[m] else nm[m] for m in order], fontsize=8)
    a2.axvline(0, color=MUTED, lw=0.8)
    a2.set_xlabel("$k per day with the rule, 95% CI (paired block bootstrap)", fontsize=8.5, color=MUTED)
    a2.set_title("(b) each model acts after its own inference latency", loc="left", fontsize=10)
    for ax in (a1, a2):
        ax.tick_params(labelsize=8)
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    a1.yaxis.grid(True, color="#e4e3df", lw=0.8, zorder=0)
    a2.xaxis.grid(True, color="#e4e3df", lw=0.8, zorder=0)
    fig.tight_layout()
    out = REPO / "poster/figures/pnl_rules.png" if POSTER else REPO / "results/pnl/pnl_rules.png"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
