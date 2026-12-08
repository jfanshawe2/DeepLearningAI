"""Paired block bootstrap of the market-making PnL (2-tick spread rule, 10 us own infrastructure latency, no rebate,
untouched days). Nothing is retrained: saved predictions only.

Each stock-day (3 stocks x 4 days) is cut into 30-minute blocks of trading time (~13 per stock-day, 156 in all);
every fill's PnL is booked to the block it happens in. A resample draws 156 blocks with replacement, the SAME blocks
for every model (paired), and recomputes $/day. 10,000 resamples, percentile 95% intervals. Blocks keep the
autocorrelation of fills and mark-outs within 30 minutes; they do not capture day-level regime risk, so the whole
analysis is repeated with Jun 12 2026 left out.

DeepLOB is run at two latencies with the same predictions: PyTorch eager (1.76 ms) and its best optimised CPU
runtime (ONNX Runtime, results/latency/latency.json -> deeplob.best_cpu_optimised).

    python code/sim/pnl_bootstrap.py   -> results/pnl/bootstrap.json, prints the tables
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
import pnl_backtest as pb  # noqa: E402

BLOCK_NS = 30 * 60 * 10**9
B_RESAMPLES = 10_000
MODELS = ["none", "random", "mlp_kd", "raw_conv", "lgbm", "deeplob", "deeplob_opt"]
PAIRS = [("mlp_kd", "deeplob"), ("raw_conv", "deeplob"), ("lgbm", "deeplob"),
         ("mlp_kd", "deeplob_opt"), ("raw_conv", "deeplob_opt"), ("lgbm", "deeplob_opt"),
         ("mlp_kd", "random"), ("raw_conv", "random"), ("lgbm", "random"), ("deeplob", "random"),
         ("deeplob_opt", "deeplob")]


def block_pnl(back):
    lat = pb.latencies_ms()
    L = json.loads((config.RESULTS_DIR / "latency" / "latency.json").read_text())["deeplob"]["best_cpu_optimised"]
    lat["deeplob_opt"] = L["p50"] / 1e3
    base = json.loads((pb.OUT / "metrics.json").read_text())["theta"]
    rows, P = pb.split_data("oos")
    P["deeplob_opt"] = P["deeplob"]
    ts_all = rows["ts"].to_numpy()
    out, keys = {m: [] for m in MODELS}, []
    for day in rows["day"].unique().sort().to_list():
        for sym in config.SYMBOLS:
            sid = config.CANDIDATES.index(sym)
            mask = ((rows["day"] == day) & (rows["sym"] == sid)).to_numpy()
            ts = ts_all[mask]
            B = pb.book(day, sym)
            t0, t1 = int(ts[0]), int(ts[-1])
            nb = int((t1 - t0) // BLOCK_NS) + 1
            blk = np.clip((B["t"] - t0) // BLOCK_NS, 0, nb - 1).astype(np.int64)
            ok = (B["ask"] - B["bid"]) >= 2
            keys += [(day, sym, i) for i in range(nb)]
            for m in MODELS:
                if m == "none":
                    dt_, dv = np.zeros(0, np.int64), np.zeros(0, np.int8)
                else:
                    th = base[f"{'deeplob' if m == 'deeplob_opt' else m}/{'back' if back else 'front'}"]
                    p = P[m][mask]
                    dv = np.where(p > 0.5 + th, 1, np.where(p < 0.5 - th, -1, 0)).astype(np.int8)
                    dt_ = ts + int(round((lat[m] + 0.01) * 1e6))
                acc = np.zeros(nb)
                pb.simulate(B["t"], B["bid"], B["ask"], B["bsz"], B["asz"], B["cumb"], B["cums"], B["mid_h"],
                            dt_, dv, t0, t1, back, 0.0, ok, pb.NO_Q, blk, acc)
                out[m].append(acc)
    return {m: np.concatenate(v) for m, v in out.items()}, keys, lat


def boot(X, days, rng):
    """X: dict model -> per-block $ ; days: day of each block. Returns point and 95% CI of $/day."""
    n, nd = len(days), len(set(days))
    idx = rng.integers(0, n, size=(B_RESAMPLES, n))
    res = {}
    for m, v in X.items():
        s = v[idx].sum(1) / nd
        res[m] = dict(mean=float(v.sum() / nd), lo=float(np.percentile(s, 2.5)), hi=float(np.percentile(s, 97.5)))
    for a, b in PAIRS:
        d = X[a] - X[b]
        s = d[idx].sum(1) / nd
        res[f"{a} - {b}"] = dict(mean=float(d.sum() / nd), lo=float(np.percentile(s, 2.5)), hi=float(np.percentile(s, 97.5)),
                                 p_le_0=float((s <= 0).mean()))
    return res


def main():
    out = {"block_minutes": 30, "resamples": B_RESAMPLES, "rule": "2-tick spread, 10 us infra, no rebate"}
    for back in (False, True):
        X, keys, lat = block_pnl(back)
        days = np.array([k[0] for k in keys])
        out["latency_ms"] = lat
        q = "back" if back else "front"
        for tag, keep in (("all4", np.ones(len(days), bool)), ("ex_jun12", days != "2026-06-12")):
            r = boot({m: v[keep] for m, v in X.items()}, list(days[keep]), np.random.default_rng(0))
            r["n_blocks"] = int(keep.sum())
            out[f"{q}/{tag}"] = r
            print(f"\n{q} / {tag} ({keep.sum()} blocks): $/day [95% CI]")
            for k, v in r.items():
                if k == "n_blocks":
                    continue
                sig = "" if "-" not in k else ("  *" if v["lo"] > 0 or v["hi"] < 0 else "")
                print(f"  {k:24s} {v['mean']:9.0f}  [{v['lo']:9.0f}, {v['hi']:9.0f}]{sig}")
    (pb.OUT / "bootstrap.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
