"""Cut a short replay window for the live demo (demo/index.html) from the saved model predictions.

Writes `window.DEMO_DATA = {...}` to demo/demo_data_real.js (real data; git-ignored, because the Nasdaq sample
files carry no redistribution licence) or demo/demo_data.js (synthetic placeholder, committed). The page loads
both with <script> tags (works from file:// with no server); the real file wins when it exists.

Real data (after code/run_rebuild.sh and the out-of-sample scoring):
    python demo/build_demo_data.py --day 2025-12-16 --symbol QQQ --minutes 2          # busiest window
    python demo/build_demo_data.py --day 2025-12-16 --symbol QQQ --start 10:31:00
Synthetic placeholder (so the page can be developed before the real predictions exist):
    python demo/build_demo_data.py --synthetic

Per decision row: time (ms since the window start), best bid / ask (cents), direction of the next mid
change (y), time until it (ms), and each model's P(up). Model inference latencies come from
results/runtime/c_latency.json (C runtime) when present, else results/latency/latency.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
OUT = Path(__file__).resolve().parent / "demo_data.js"            # synthetic placeholder (committed)
OUT_REAL = Path(__file__).resolve().parent / "demo_data_real.js"  # real Nasdaq window (git-ignored: data licence)
COLORS = {"mlp_kd": "#2a78d6", "raw_conv": "#eda100", "lgbm": "#eb6834", "deeplob": "#1baf7a"}


def latencies_us():
    lat = json.loads((REPO / "results/latency/latency.json").read_text())
    us = {"mlp_kd": lat["mlp_small"]["cpu1_torchscript"]["p50"], "raw_conv": lat["student_raw_conv"]["cpu1_torchscript"]["p50"],
          "lgbm": lat["lgbm"]["cpu1_python_predict"]["p50"], "deeplob": lat["deeplob"]["cpu1_eager"]["p50"]}
    src = "TorchScript"
    c = REPO / "results/runtime/c_latency.json"
    if c.exists():
        cl = json.loads(c.read_text())
        us["mlp_kd"], us["raw_conv"] = cl["mlp"]["p50_ns"] / 1e3, cl["raw_conv"]["p50_ns"] / 1e3
        src = "C runtime"
    return us, src


def models_meta(us, src):
    return [dict(key="mlp_kd", label="Small MLP, distilled", latency_us=round(us["mlp_kd"], 3), color=COLORS["mlp_kd"]),
            dict(key="raw_conv", label="Tiny conv + raw window, distilled", latency_us=round(us["raw_conv"], 3),
                 color=COLORS["raw_conv"]),
            dict(key="lgbm", label="LightGBM", latency_us=round(us["lgbm"], 1), color=COLORS["lgbm"]),
            dict(key="deeplob", label="DeepLOB (teacher)", latency_us=round(us["deeplob"], 1), color=COLORS["deeplob"])], src


def real(day, symbol, minutes, start):
    import polars as pl
    import config
    from compress.common import best_variant
    from data import features_event as fe
    pdir = config.DATA_DIR / "predictions_oos"
    rows = pl.read_parquet(pdir / "test_rows.parquet").with_row_index("i")
    vr, _, _ = best_variant("raw_conv")
    files = {"mlp_kd": "mlp_small_kd_lgbm_a0.5", "raw_conv": f"student_raw_conv_{vr}", "lgbm": "lgbm", "deeplob": "deeplob"}
    P = {k: np.load(pdir / f"{f}_test.npy") for k, f in files.items()}
    sid = config.CANDIDATES.index(symbol)
    sel = rows.filter((pl.col("day") == day) & (pl.col("sym") == sid))
    feats = fe.load([day], [symbol]).select("ts", "mid", "spread")
    sel = sel.join(feats, on="ts", how="left")
    ts = sel["ts"].to_numpy()
    w = int(minutes * 60e9)
    if start:
        h, m, s = (int(x) for x in start.split(":"))
        t0 = (h * 3600 + m * 60 + s) * 10**9
    else:  # busiest window between 10:00 and 15:30: most mid changes within 1 ms of a decision
        lo, hi = 10 * 3600 * 10**9, int(15.5 * 3600 * 10**9) - w
        fast = (sel["dt_next_ms"].to_numpy() < 1.0).astype(int)
        cs = np.r_[0, np.cumsum(fast)]
        cand = np.arange(lo, hi, 5 * 10**9)
        cnt = cs[np.searchsorted(ts, cand + w)] - cs[np.searchsorted(ts, cand)]
        t0 = int(cand[np.argmax(cnt)])
    win = sel.filter((pl.col("ts") >= t0) & (pl.col("ts") < t0 + w))
    idx = win["i"].to_numpy()
    mid, spr = win["mid"].to_numpy(), win["spread"].to_numpy()
    hh, mm, ss = t0 // 3_600_000_000_000, (t0 // 60_000_000_000) % 60, (t0 // 1_000_000_000) % 60
    note = ("busiest window of the day (most price moves within 1 ms of a decision), which favours fast models"
            if not start else "window chosen by hand")
    return dict(synthetic=False, symbol=symbol, day=day, start=f"{hh:02d}:{mm:02d}:{ss:02d}", window_note=note,
                t_ms=((win["ts"].to_numpy() - t0) / 1e6).round(4).tolist(),
                bid=(mid - spr / 2).round(1).tolist(), ask=(mid + spr / 2).round(1).tolist(),
                y=win["y_next"].to_list(), dt_ms=win["dt_next_ms"].to_numpy().round(4).tolist(),
                p={k: P[k][idx].round(4).tolist() for k in P})


def synthetic(minutes, seed=0):
    rng = np.random.default_rng(seed)
    n = int(minutes * 60 * 12)                       # ~12 decision rows a second, like QQQ after thinning
    t = np.sort(rng.uniform(0, minutes * 60_000, n))
    dt = rng.lognormal(np.log(3.0), 1.6, n)          # ms to the next mid change: median ~3 ms, heavy tail
    y = rng.integers(0, 2, n)
    mid = 62_300 + np.cumsum(np.where(rng.random(n) < 0.3, np.where(y == 1, 0.5, -0.5), 0.0))
    spr = np.where(rng.random(n) < 0.8, 1.0, 2.0)
    signal = rng.normal(0, 1, n)                     # shared signal: models make correlated mistakes
    def model(acc_shift, noise):
        # shared noise term = the part of the market every model gets wrong together
        z = (2 * y - 1) * acc_shift + 0.7 * signal + rng.normal(0, noise * 0.7, n)
        return np.clip(1 / (1 + np.exp(-z)), 0.01, 0.99)
    p = {"mlp_kd": model(0.42, 1.0), "raw_conv": model(0.45, 1.0), "lgbm": model(0.44, 1.0), "deeplob": model(0.45, 1.0)}
    return dict(synthetic=True, symbol="QQQ", day="synthetic", start="10:30:00", t_ms=t.round(4).tolist(),
                bid=(mid - spr / 2).round(1).tolist(), ask=(mid + spr / 2).round(1).tolist(), y=y.tolist(),
                dt_ms=dt.round(4).tolist(), p={k: v.round(4).tolist() for k, v in p.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="2025-12-16")
    ap.add_argument("--symbol", default="QQQ")
    ap.add_argument("--minutes", type=float, default=2.0)
    ap.add_argument("--start", default=None, help="HH:MM:SS ET; default = busiest window")
    ap.add_argument("--synthetic", action="store_true")
    a = ap.parse_args()
    us, src = latencies_us()
    meta, src = models_meta(us, src)
    data = synthetic(a.minutes) if a.synthetic else real(a.day, a.symbol, a.minutes, a.start)
    data.update(models=meta, latency_source=src, cost_ticks=0.5)
    out = OUT if a.synthetic else OUT_REAL
    out.write_text("window.DEMO_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {out} ({len(data['t_ms']):,} decision rows, {'SYNTHETIC' if data['synthetic'] else data['day']})")


if __name__ == "__main__":
    main()
