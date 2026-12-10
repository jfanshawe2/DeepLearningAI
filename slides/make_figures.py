"""Figures for the slide deck (Nasdaq part). Written to slides/figures/ in the template's palette.

  adverse    E[V | fill]: average mid move after our fill, signed against us, for the naive maker and two models
  speed      how soon the next mid move comes after a book update (CDF) vs each model's inference latency
  deeplob    DeepLOB input (a real 100-update x 40 window) with the convolution kernels, and the block diagram
  race_gif   animated cumulative PnL of the trading replay (2-tick rule), from demo/trading_data_real.js

    python slides/make_figures.py [adverse speed deeplob race_gif]
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "sim"))
OUT = REPO / "slides" / "figures"
NAVY, BLUE, LBLUE, ORANGE, INK, MUTED, GRID = "#1F3864", "#2E75B6", "#9DC3E6", "#F4B183", "#262626", "#595959", "#D0D7E5"
RED, GREEN, GOLD = "#C0504D", "#3A9E6E", "#E6A100"
plt.rcParams.update({"font.family": "Calibri" if "Calibri" in {f.name for f in matplotlib.font_manager.fontManager.ttflist} else "DejaVu Sans",
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 12})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(True, color=GRID, lw=0.7, zorder=0)


# ------------------------------------------------------------------------------------------------ adverse selection
def adverse():
    """Markout of every fill on Dec 16 2025 QQQ (untouched day), front of queue, base strategy, 10 us network."""
    import importlib.util
    import pnl_backtest as pb
    spec = importlib.util.spec_from_file_location("btd", REPO / "demo" / "build_trading_demo.py")
    btd = importlib.util.module_from_spec(spec); spec.loader.exec_module(btd)
    rows, P = pb.split_data("oos")
    lat = pb.latencies_ms()
    import config
    day, sym = "2025-12-16", "QQQ"
    sid = config.CANDIDATES.index(sym)
    mask = ((rows["day"] == day) & (rows["sym"] == sid)).to_numpy()
    ts = rows["ts"].to_numpy()[mask]
    B = pb.book(day, sym)
    t0, t1 = int(max(ts[0], 10 * 3600e9)), int(min(ts[-1], 15.5 * 3600e9))
    lo, hi = int(np.searchsorted(B["t"], t0 - 1e9)), int(np.searchsorted(B["t"], t1 + 2e9))
    mid = 0.5 * (B["bid"] + B["ask"]).astype(float)
    taus = np.array([0.0001, 0.001, 0.01, 0.1, 1, 10, 100, 1000])   # ms
    res = {}
    for m in ("none", "raw_conv", "deeplob"):
        dt_, dv = btd.decisions(m, ts, P, lat, mask)
        fills, _ = btd.sim_record(B, lo, hi, dt_, dv, t0, t1, 1)
        f = np.array(fills, dtype=float)
        tf, side, px = f[:, 0], f[:, 1], f[:, 2]
        i0 = np.searchsorted(B["t"], tf, side="right") - 1
        m0 = mid[i0]
        curve = []
        for tau in taus:
            j = np.minimum(np.searchsorted(B["t"], tf + tau * 1e6, side="right") - 1, len(mid) - 1)
            move = mid[j] - m0
            curve.append(float(np.mean(np.where(side > 0, -move, move))))   # sold (side +1): loses if price rises
        half = float(np.mean(np.where(side > 0, px - m0, m0 - px)))
        res[m] = dict(curve=curve, half_spread=half, fills=len(f))
        print(m, len(f), "half-spread", round(half, 3), "markout 1s", round(curve[taus.tolist().index(1000)], 3))
    (OUT / "adverse.json").write_text(json.dumps(dict(taus_ms=taus.tolist(), **res), indent=1))
    plot_adverse(taus, res)


def plot_adverse(taus=None, res=None):
    if res is None:
        d = json.loads((OUT / "adverse.json").read_text()); taus = np.array(d["taus_ms"]); res = d
    v = res["none"]; half = v["half_spread"]
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=200)
    ax.fill_between(taus, v["curve"], 0, color="#F8CBAD", alpha=0.6, zorder=1)
    ax.plot(taus, v["curve"], "-o", ms=5, lw=2.8, color=RED, zorder=3, label="price move after our fill (adverse)")
    ax.axhline(0, color=INK, lw=0.8)
    ax.axhline(-half, color=NAVY, lw=1.6, ls="--", zorder=2, label=f"half-spread we earn: {half:.2f}¢")
    m1 = v["curve"][list(taus).index(1000)]
    ax.annotate(f"E[V | fill] = {half:.2f} − {-m1:.2f} = {round(half, 2) + round(m1, 2):+.2f}¢ per share", xy=(1000, m1), xytext=(0.0004, -0.56),
                fontsize=11, color=INK, arrowprops=dict(arrowstyle="->", color=MUTED))
    ax.set_xscale("log")
    ax.set_xlabel("time after our fill (ms)")
    ax.set_ylabel("price move in our favour (¢ / share)")
    ax.set_title("Naive maker, QQQ, untouched day: filled, then run over", loc="left", fontsize=12.5, color=NAVY)
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "adverse.png")
    print("wrote adverse.png")


# ------------------------------------------------------------------------------------------------ speed
def speed():
    import config
    from data import features_event as fe
    dt = np.concatenate([fe.load([d], config.SYMBOLS)["dt_next_ms"].to_numpy() for d in ["2025-12-16", "2025-12-17", "2025-12-18"]])
    dt = np.sort(dt[np.isfinite(dt) & (dt > 0)])
    lat = json.loads((REPO / "results/latency/latency.json").read_text())
    cl = json.loads((REPO / "results/runtime/c_latency.json").read_text())
    marks = [("Feature MLP (C)", cl["mlp"]["p50_ns"] / 1e6, "#2E75B6"), ("Mini-DeepLOB (C)", cl["raw_conv"]["p50_ns"] / 1e6, GOLD),
             ("LightGBM", lat["lgbm"]["cpu1_python_predict"]["p50"] / 1e3, GREEN),
             ("DeepLOB, ONNX", lat["deeplob"]["best_cpu_optimised"]["p50"] / 1e3, "#E07B78"), ("DeepLOB, PyTorch", lat["deeplob"]["cpu1_eager"]["p50"] / 1e3, RED)]
    fig, ax = plt.subplots(figsize=(6.6, 4.0), dpi=200)
    y = np.arange(1, len(dt) + 1) / len(dt)
    idx = np.unique(np.geomspace(1, len(dt), 2000).astype(int)) - 1
    ax.plot(dt[idx], 100 * y[idx], color=NAVY, lw=2.6, zorder=3)
    for i, (name, ms, c) in enumerate(marks):
        share = 100 * np.searchsorted(dt, ms) / len(dt)
        lat_s = f"{ms * 1000:.1f} µs" if ms < 0.01 else (f"{ms * 1000:.0f} µs" if ms < 1 else f"{ms:.2f} ms")
        ax.axvline(ms, color=c, lw=1.8, ls="--", zorder=2, label=f"{name} ({lat_s}): {share:.0f}% of moves already gone")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=0.95, fontsize=9.5, loc="upper left")
    ax.set_xscale("log")
    ax.set_xlim(1e-4, 1e4)
    ax.set_ylim(0, 100)
    ax.set_xlabel("time from a book update to the next mid-price move (ms)")
    ax.set_ylabel("share of moves (%)")
    ax.set_title(f"{100 * np.searchsorted(dt, 1.0) / len(dt):.0f}% of price moves come within 1 ms", loc="left", fontsize=13, color=NAVY)
    style(ax)
    fig.tight_layout()
    fig.savefig(OUT / "speed.png")
    print("wrote speed.png")


# ------------------------------------------------------------------------------------------------ deeplob input + architecture
def deeplob():
    from matplotlib.patches import FancyBboxPatch, Rectangle
    from models.train_deeplob_itch import raw_book, PRICE
    ts, X = raw_book("2025-12-16", "QQQ")
    i = int(np.searchsorted(ts, int(11 * 3600e9)))
    Z = X[i:i + 100].astype(float)                      # (100 updates, 40) FI-2010 order: ap, as, bp, bs per level
    P, S = Z[:, PRICE], Z[:, ~PRICE]
    Z[:, PRICE] = (P - P.mean()) / (P.std() + 1e-9)
    Z[:, ~PRICE] = (np.log1p(S) - np.log1p(S).mean()) / (np.log1p(S).std() + 1e-9)
    # (a) input with kernels drawn to scale: x = time (updates), y = the 40 book numbers
    fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=200)
    ax.imshow(Z.T, aspect="auto", cmap="RdBu_r", vmin=-2.5, vmax=2.5, interpolation="nearest")
    kern = [(55, 0, 1, 2, ORANGE, "1×2, stride 2: price + size of one quote"), (64, 0, 1, 4, "#00B050", "1×2 on that: ask + bid of a level"),
            (73, 0, 1, 40, "#FFC000", "1×10: across all 10 levels"), (82, 8, 4, 1, "#7030A0", "4×1: across 4 updates in time")]
    for x, y, w, h, c, lab in kern:
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), w, h, fill=False, ec=c, lw=2.4, label=lab))
    ax.set_xlabel("the last 100 book updates  →  now")
    ax.set_ylabel("40 book numbers")
    ax.set_yticks([0, 4, 16, 36], ["level 1", "level 2", "level 5", "level 10"], fontsize=9)
    leg = ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=9)
    for t_, (_, _, _, _, c, _) in zip(leg.get_texts(), kern):
        pass
    ax.set_title("QQQ, Dec 16 2025, 11:00 ET (z-scored)", loc="left", fontsize=11, color=NAVY)
    fig.tight_layout()
    fig.savefig(OUT / "deeplob_input.png")
    # (b) block diagram, sized for half a slide
    fig, bx = plt.subplots(figsize=(7.2, 2.0), dpi=220)
    bx.axis("off"); bx.set_xlim(0, 120); bx.set_ylim(0, 30)
    blocks = [("Conv 1", "1×2 /2\n4×1, 4×1", NAVY), ("Conv 2", "1×2 /2\n4×1, 4×1", NAVY), ("Conv 3", "1×10\n4×1, 4×1", NAVY),
              ("Inception", "3×1 | 5×1\n| pool", BLUE), ("LSTM", "64 units", "#7F6000"), ("Output", "P(up)", "#843C0C")]
    for k, (a_, b_, c) in enumerate(blocks):
        x = 1 + k * 20
        bx.add_patch(FancyBboxPatch((x, 2), 16.5, 25, boxstyle="round,pad=0.3,rounding_size=2", fc=c, ec=c))
        bx.text(x + 8.25, 20, a_, ha="center", va="center", color="white", fontsize=12, fontweight="bold")
        bx.text(x + 8.25, 10, b_, ha="center", va="center", color="white", fontsize=10, linespacing=1.3)
        if k < 5:
            bx.annotate("", xy=(x + 20.2, 14.5), xytext=(x + 17.2, 14.5), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=1.8))
    fig.tight_layout(pad=0.1)
    fig.savefig(OUT / "deeplob_arch.png")
    print("wrote deeplob_input.png, deeplob_arch.png")


# ------------------------------------------------------------------------------------------------ animated race (the quick sim)
def race_gif():
    from matplotlib.animation import FuncAnimation, PillowWriter
    txt = (REPO / "demo" / "trading_data_real.js").read_text()
    D = json.loads(txt[txt.index("{"):txt.rstrip().rstrip(";").rindex("}") + 1])
    keys = [("a3/raw_conv", "Mini-DeepLOB (1.5 µs)", GOLD), ("a3/mlp_kd", "Feature MLP (0.5 µs)", BLUE), ("a3/lgbm", "LightGBM (27 µs)", GREEN),
            ("a3/deeplob", "DeepLOB (1.76 ms)", RED), ("a3/random", "Random side", "#A6A6A6"), ("a3/none", "No model", "#595959")]
    W_MS = D["window_s"] * 1000
    series = {}
    for k, lab, c in keys:
        f = D["fills"][k]
        t = np.array([0] + [x[0] for x in f] + [W_MS]); v = np.cumsum([0] + [x[3] for x in f]); v = np.r_[v, v[-1]]
        series[k] = (t, v)
    lo = min(v.min() for _, v in series.values()) - 5; hi = max(v.max() for _, v in series.values()) + 8
    fig, ax = plt.subplots(figsize=(8.0, 4.2), dpi=110)
    frames = 120
    def draw(fi):
        ax.clear(); style(ax)
        tn = W_MS * (fi + 1) / frames
        for k, lab, c in keys:
            t, v = series[k]
            j = np.searchsorted(t, tn, side="right")
            tt = np.r_[t[:j], tn]; vv = np.r_[v[:j], v[j - 1]]
            ax.step(tt / 1000, vv, where="post", color=c, lw=2.6 if "none" not in k and "random" not in k else 1.6,
                    ls="--" if ("none" in k or "random" in k) else "-")
            ax.plot([], [], color=c, lw=2.6, label=f"{lab}: ${vv[-1]:+.0f}")
        ax.axhline(0, color=INK, lw=0.8)
        ax.set_xlim(0, D["window_s"]); ax.set_ylim(lo, hi)
        ax.legend(loc="upper left", fontsize=8.5, frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
        ax.set_xlabel("seconds (QQQ, Dec 16 2025, 15:00 ET, held-out day)")
        ax.set_ylabel("cumulative PnL, 100-share lot ($)")
        ax.set_title("Two minutes of market making, quoting only at spreads of 2 ticks or more", loc="left", fontsize=11, color=NAVY)
        fig.tight_layout()
    anim = FuncAnimation(fig, draw, frames=frames)
    import shutil, tempfile
    tmp = Path(tempfile.mkdtemp()) / "race.gif"           # write locally, then copy (OneDrive can time out mid-write)
    anim.save(tmp, writer=PillowWriter(fps=12))
    shutil.copyfile(tmp, OUT / "race.gif")
    draw(frames - 1); fig.savefig(OUT / "race_final.png", dpi=200)
    print("wrote race.gif")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["adverse", "speed", "deeplob", "race_gif"]
    for name in todo:
        globals()[name]()
