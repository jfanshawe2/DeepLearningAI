"""Accuracy vs batch-1 inference latency for every model and deployment (test day Dec 12).

Reads results/latency/latency.json (TorchScript / PyTorch / LightGBM), results/quant/<arch>.json (C runtime,
float and int8, dense and pruned), results/distill*/metrics.json and results/deeplob_itch/metrics.json.
Writes results/pareto.png.

    python code/analysis/plot_pareto.py
"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import os
R = Path(__file__).resolve().parents[2] / "results"
POSTER = bool(os.environ.get("POSTER"))       # wide variant for the poster -> poster/figures/pareto.png
PF = Path(__file__).resolve().parents[2] / "poster" / "figures"
BLUE, ORANGE, AQUA, YELLOW, GREY, INK, MUTED = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a8984", "#0b0b0b", "#52514e"


OFFSETS = {"Mini-DeepLOB, C float": ((9, -3), "left"), "Mini-DeepLOB, C int8 (clip)": ((2, -13), "left")}


def main():
    lat = json.loads((R / "latency/latency.json").read_text())
    dl = json.loads((R / "deeplob_itch/metrics.json").read_text())["test"]["acc"]
    ref = json.loads((R / "learning_curve/event.json").read_text())["3"]
    q = {a: json.loads((R / f"quant/{a}.json").read_text()) for a in ("mlp", "raw_conv")}
    mean = lambda rows: float(np.mean([x["test"]["acc"] for x in rows]))  # noqa: E731
    pts = [  # (label, latency_us, accuracy, colour, marker, annotate)
        ("DeepLOB, PyTorch CPU", lat["deeplob"]["cpu1_eager"]["p50"], dl, AQUA, "o", True),
        ("LightGBM, Python call", lat["lgbm"]["cpu1_python_predict"]["p50"], ref["lgbm"]["acc"], ORANGE, "o", True),
        ("Feature MLP, TorchScript", lat["mlp_small"]["cpu1_torchscript"]["p50"], q["mlp"]["dense"]["float"]["test"]["acc"], BLUE, "s", True),
        ("Mini-DeepLOB, TorchScript", lat["student_raw_conv"]["cpu1_torchscript"]["p50"], q["raw_conv"]["dense"]["float"]["test"]["acc"], YELLOW, "s", True),
    ]
    for arch, col, name in (("mlp", BLUE, "Feature MLP"), ("raw_conv", YELLOW, "Mini-DeepLOB")):
        d, p = q[arch]["dense"], q[arch]["pruned"]
        pts += [(f"{name}, C float", d["float"]["c"]["p50_ns"] / 1e3, d["float"]["test"]["acc"], col, "D", True),
                (f"{name}, C int8 (clip)", d["qat_clip"][0]["c"]["p50_ns"] / 1e3, mean(d["qat_clip"]), col, "^", True),
                (f"{name}, C int8 (per-tensor)", d["qat"][0]["c"]["p50_ns"] / 1e3, mean(d["qat"]), col, "v", False),
                (f"{name} pruned {p['model'].split(' ', 1)[1]}, C int8 (clip)", p["qat_clip"][0]["c"]["p50_ns"] / 1e3,
                 mean(p["qat_clip"]), col, "*", True)]
    for lab, *_ in pts:   # pruned tiny conv: label above-left, clear of the cluster
        if lab.startswith("Mini-DeepLOB pruned"):
            OFFSETS[lab] = ((8, 6), "left")
    fig, ax = plt.subplots(figsize=(12, 2.7) if POSTER else (9.5, 5.2), dpi=200)
    for lab, x, y, c, m, ann in pts:
        ax.scatter(x, y, color=c, marker=m, s=110 if m == "*" else 60, edgecolor="white", linewidth=0.8, zorder=4)
        if ann:
            off, ha = OFFSETS.get(lab, ((7, -3) if "TorchScript" in lab else (7, 4), "left"))
            ax.annotate(lab, (x, y), xytext=off, textcoords="offset points", fontsize=7.5, color=INK, ha=ha)
    ax.set_xscale("log")
    ax.set_xlabel("Batch-1 inference latency, one CPU core (µs, log scale)", color=MUTED)
    ax.set_ylabel("Test accuracy (Dec 12)", color=MUTED)
    if not POSTER:
        ax.set_title("The distilled mini-DeepLOB in C matches or beats DeepLOB's accuracy at 1/1,000 to 1/3,000 of its "
                     "latency", loc="left", fontsize=9.5)
    ax.yaxis.grid(True, color="#e4e3df", lw=0.8)
    ax.xaxis.grid(True, color="#e4e3df", lw=0.5, which="major")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker=m, ls="", color=GREY, markersize=7, label=l) for m, l in
               (("o", "reference models"), ("s", "TorchScript"), ("D", "C runtime, float32"),
                ("^", "C, int8 (first-layer clip)"), ("v", "C, int8 (per-tensor 99.99%)"), ("*", "C, pruned + int8"))]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, loc="lower right", ncol=2 if POSTER else 1)
    fig.text(0.01, 0.005, "Apple M1 Max, single thread, p50. Accuracy: mean of 3 seeds for quantised models. "
             "Students are distilled (feature MLP from LightGBM, mini-DeepLOB from DeepLOB + LightGBM).",
             fontsize=7, color=GREY)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = PF / "pareto.png" if POSTER else R / "pareto.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
