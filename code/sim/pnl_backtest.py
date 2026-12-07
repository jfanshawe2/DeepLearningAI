"""Base market-making PnL backtest: does each model's prediction, charged its latency, make a market maker money?

Strategy (identical for every model; only the predictor changes):
  * Quote 1 lot at the best bid and the best ask, re-joining whenever the best price moves.
  * At each decision row the model gives P(up). If P(up) > 0.5 + theta, pull the ask (it is about to be lifted
    by a rising price); if P(up) < 0.5 - theta, pull the bid; otherwise quote both. The decision takes effect at
    t + model inference latency + own infrastructure latency and holds until the next one lands.
  * Baselines: "no model" (always quote both sides) and "perfect predictor" (knows the next move, no inference time).
Fills come from the real DISPLAYED executions in the data (book_events cum_buy_disp / cum_sell_disp; hidden-order
trades excluded): aggressive buy volume between two book updates trades at the earlier best ask, sell volume at the
earlier best bid. We fill once that volume exceeds the queue ahead of us.
  front  optimistic: when a NEW price level forms, being fast puts us at its front (nothing ahead of us)
  back   pessimistic: we always join behind the whole visible size
In both, after a fill (or after pulling and re-quoting at the same price) we re-join at the back; cancellations ahead
of us are ignored (pessimistic).
PnL per fill, in cents per share, marked out at mid-price H later (default 1 s):
  sell at ask a: a - mid(t + H)        buy at bid b: mid(t + H) - b       (+ maker rebate per share, scenario)
= half-spread earned minus the adverse move. Summed per day for a 100-share lot, cents/share = dollars/day.
Inventory is not carried (each fill is marked out independently, as if hedged at the mid H later); one fill per side
per book update at most; non-reactive replay (our orders do not change the market).

theta is chosen per model and queue mode on the validation day (Dec 11) at 10 us own latency; the test day (Dec 12)
and the untouched days (Dec 16-18 2025, Jun 12 2026) are scored once with it.

    python code/sim/pnl_backtest.py

Outputs: results/pnl/metrics.json, results/pnl/pnl.png
"""
import json
import sys
from pathlib import Path

import numba as nb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from compress.common import OOS_DAYS, best_variant  # noqa: E402
from data import features_event as fe  # noqa: E402

OUT = config.RESULTS_DIR / "pnl"
H_NS = 1_000_000_000                      # markout horizon: 1 s
INFRA_MS = [0.001, 0.01, 0.1, 1.0, 10.0]
THETAS = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.6]   # 0.6 = never pull (same as no model)
REBATE_C = 0.20                           # maker rebate scenario, cents per share


@nb.njit(cache=True)
def simulate(t, bid, ask, bsz, asz, cumb, cums, mid_h, dec_t, dec_v, t0, t1, back, rebate):
    """Returns n_buy, n_sell, pnl_cents, spread_cents, adverse_cents (per share, summed over fills).
    Queue model: we join a price level behind the visible size (qa = displayed size), except in front mode when the
    level is NEW at that moment (being fast buys the front: qa = 0). After a fill, or after pulling and re-quoting at
    the same price, we re-join at the back. Displayed executions at our price reduce the queue ahead of us; we fill
    when they exceed it (cancellations ahead of us are ignored)."""
    n = t.shape[0]
    m = dec_t.shape[0]
    j, d = 0, 0
    my_a, my_b, qa, qb = -1, -1, 0, 0
    prev_a, prev_b = -1, -1
    nb_, ns_, pnl, spr, adv = 0, 0, 0.0, 0.0, 0.0
    for k in range(1, n):
        tk = t[k - 1]
        a, b = ask[k - 1], bid[k - 1]
        new_a, new_b = a != prev_a, b != prev_b
        prev_a, prev_b = a, b
        if tk < t0 or tk > t1:
            my_a, my_b = -1, -1
            continue
        while j < m and dec_t[j] <= tk:
            d = dec_v[j]
            j += 1
        ask_on, bid_on = d != 1, d != -1
        if ask_on:
            if my_a != a:
                qa = 0 if (not back and new_a) else asz[k - 1]
                my_a = a
        else:
            my_a = -1
        if bid_on:
            if my_b != b:
                qb = 0 if (not back and new_b) else bsz[k - 1]
                my_b = b
        else:
            my_b = -1
        bv, sv = cumb[k] - cumb[k - 1], cums[k] - cums[k - 1]
        mid0 = 0.5 * (a + b)
        if ask_on and bv > 0:
            if bv > qa:            # the volume reached us: sell 1 lot at a, then re-join at the back
                ns_ += 1
                pnl += a - mid_h[k] + rebate
                spr += a - mid0
                adv += mid_h[k] - mid0
                qa = asz[k] if ask[k] == a else 0
            else:
                qa -= bv
        if bid_on and sv > 0:
            if sv > qb:
                nb_ += 1
                pnl += mid_h[k] - b + rebate
                spr += mid0 - b
                adv += mid0 - mid_h[k]
                qb = bsz[k] if bid[k] == b else 0
            else:
                qb -= sv
    return nb_, ns_, pnl, spr, adv


def book(day, sym):
    b = pl.read_parquet(config.DATA_DIR / "book_events" / day / f"{sym}.parquet",
                        columns=["ts", "bp1", "ap1", "bs1", "as1", "cum_buy_disp", "cum_sell_disp"])
    t = b["ts"].to_numpy()
    bid, ask = b["bp1"].to_numpy().astype(np.int64), b["ap1"].to_numpy().astype(np.int64)
    mid = 0.5 * (bid + ask)
    idx = np.minimum(np.searchsorted(t, t + H_NS, side="right") - 1, len(t) - 1)
    return dict(t=t, bid=bid, ask=ask, bsz=b["bs1"].to_numpy().astype(np.int64), asz=b["as1"].to_numpy().astype(np.int64),
                cumb=b["cum_buy_disp"].to_numpy().astype(np.int64), cums=b["cum_sell_disp"].to_numpy().astype(np.int64),
                mid_h=mid[idx])


def latencies_ms():
    lat = json.loads((config.RESULTS_DIR / "latency" / "latency.json").read_text())
    cl = json.loads((config.RESULTS_DIR / "runtime" / "c_latency.json").read_text())
    return {"none": 0.0, "oracle": 0.0, "random": 0.0, "mlp_kd": cl["mlp"]["p50_ns"] / 1e6, "raw_conv": cl["raw_conv"]["p50_ns"] / 1e6,
            "lgbm": lat["lgbm"]["cpu1_python_predict"]["p50"] / 1e3, "deeplob": lat["deeplob"]["cpu1_eager"]["p50"] / 1e3}


def split_data(name):
    """Decision rows (ts, sym, day, y) and each model's P(up), in the same row order."""
    vr, _, _ = best_variant("raw_conv")
    P, D = config.DATA_DIR / "predictions", config.DATA_DIR / "predictions_oos"
    if name == "val":
        rows = fe.load(config.SPLIT["val"], config.SYMBOLS).select("ts", "sym", "day", "y_next")
        p = {"mlp_kd": np.load(P / "mlp_small_kd_lgbm_a0.5_val.npy"), "raw_conv": np.load(P / f"student_raw_conv_{vr}_val.npy"),
             "lgbm": np.load(config.DATA_DIR / "teachers" / "lgbm_val.npy"),
             "deeplob": np.load(config.DATA_DIR / "deeplob_itch" / "p_up_val_seed0.npy")}
    elif name == "test":
        rows = fe.load(config.SPLIT["test"], config.SYMBOLS).select("ts", "sym", "day", "y_next")
        p = {"mlp_kd": np.load(P / "mlp_small_kd_lgbm_a0.5_test.npy"), "raw_conv": np.load(P / f"student_raw_conv_{vr}_test.npy"),
             "lgbm": np.load(P / "lgbm_test.npy"), "deeplob": np.load(config.DATA_DIR / "deeplob_itch" / "p_up_test_seed0.npy")}
    else:
        rows = fe.load(OOS_DAYS, config.SYMBOLS).select("ts", "sym", "day", "y_next")
        p = {"mlp_kd": np.load(D / "mlp_small_kd_lgbm_a0.5_test.npy"), "raw_conv": np.load(D / f"student_raw_conv_{vr}_test.npy"),
             "lgbm": np.load(D / "lgbm_test.npy"), "deeplob": np.load(D / "deeplob_test.npy")}
    p["oracle"] = rows["y_next"].to_numpy().astype(np.float64)
    # control: a random predictor pulls a random side, so it quotes as little as the models but knows nothing
    p["random"] = np.random.default_rng(0).uniform(0, 1, rows.height)
    for k, v in p.items():
        assert len(v) == rows.height, (name, k)
    return rows, p


def run_split(name, models, lat, settings):
    """settings: list of (model, theta, infra_ms, back, rebate). Returns {setting: summed results over stock-days}."""
    rows, P = split_data(name)
    out, per_day = {}, {}
    for day in rows["day"].unique().sort().to_list():
        for sym in config.SYMBOLS:
            sid = config.CANDIDATES.index(sym)
            mask = ((rows["day"] == day) & (rows["sym"] == sid)).to_numpy()
            ts = rows["ts"].to_numpy()[mask]
            B = book(day, sym)
            t0, t1 = int(ts[0]), int(ts[-1])
            for s in settings:
                model, theta, infra, back, rebate = s
                if model == "none":
                    dt_, dv = np.zeros(0, np.int64), np.zeros(0, np.int8)
                else:
                    p = P[model][mask]
                    dv = np.where(p > 0.5 + theta, 1, np.where(p < 0.5 - theta, -1, 0)).astype(np.int8)
                    dt_ = ts + int(round((lat[model] + infra) * 1e6))
                r = simulate(B["t"], B["bid"], B["ask"], B["bsz"], B["asz"], B["cumb"], B["cums"], B["mid_h"],
                             dt_, dv, t0, t1, back, rebate)
                acc = out.setdefault(s, np.zeros(5))
                acc += np.array(r, dtype=np.float64)
                pd_ = per_day.setdefault(s, {})
                pd_[day] = pd_.get(day, 0.0) + float(r[2])
    n_days = rows["day"].n_unique()
    return {s: dict(fills=float(v[0] + v[1]) / n_days, pnl_usd_per_day=float(v[2]) / n_days,
                    pnl_per_day=per_day[s], pnl_sd_across_days=float(np.std(list(per_day[s].values()), ddof=1)) if n_days > 1 else None,
                    spread_c_per_fill=float(v[3] / max(v[0] + v[1], 1)), adverse_c_per_fill=float(v[4] / max(v[0] + v[1], 1)))
            for s, v in out.items()}, n_days


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lat = latencies_ms()
    models = ["none", "oracle", "random", "mlp_kd", "raw_conv", "lgbm", "deeplob"]
    # 1) theta per model and queue mode, chosen on the validation day at 10 us own latency, no rebate
    val_settings = [(m, th, 0.01, back, 0.0) for m in models if m != "none" for th in THETAS for back in (False, True)]
    val, _ = run_split("val", models, lat, val_settings)
    theta = {}
    for m in models:
        for back in (False, True):
            if m == "none":
                theta[(m, back)] = 0.0
                continue
            theta[(m, back)] = max(THETAS, key=lambda th: val[(m, th, 0.01, back, 0.0)]["pnl_usd_per_day"])
    print("theta chosen on validation:", {f"{m}/{'back' if b else 'front'}": t for (m, b), t in theta.items()}, flush=True)
    # 2) test day and untouched days with the chosen theta, latency sweep, both rebate scenarios
    settings = [(m, theta[(m, back)], infra, back, rb) for m in models for infra in INFRA_MS for back in (False, True)
                for rb in (0.0, REBATE_C)]
    res = {"assumptions": dict(markout_s=H_NS / 1e9, lot_shares=100, rebate_scenario_c=REBATE_C, infra_ms=INFRA_MS,
                               model_latency_ms=lat, note="1 lot each side, no inventory carried (marked out at mid 1 s "
                               "later), non-reactive replay, fills from real trades; back-of-queue ignores cancellations "
                               "ahead of us (pessimistic)"),
           "theta": {f"{m}/{'back' if b else 'front'}": t for (m, b), t in theta.items()}}
    for split in ("test", "oos"):
        r, n_days = run_split(split, models, lat, settings)
        res[split] = dict(n_days=n_days, rows=[dict(model=s[0], theta=s[1], infra_ms=s[2], queue="back" if s[3] else "front",
                                                    rebate_c=s[4], **v) for s, v in r.items()])
        for back in (False, True):
            for rb in (0.0, REBATE_C):
                line = " | ".join(f"{m} {r[(m, theta[(m, back)], 0.01, back, rb)]['pnl_usd_per_day']:8.0f}" for m in models)
                print(f"{split:4s} {'back ' if back else 'front'} rebate {rb:.2f}c @10us: $/day per 100-share lot: {line}",
                      flush=True)
    (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    plot(res, models)


def replot():
    """Redraw from results/pnl/metrics.json (use POSTER=1 for the poster version)."""
    plot(json.loads((OUT / "metrics.json").read_text()), ["none", "oracle", "random", "mlp_kd", "raw_conv", "lgbm", "deeplob"])


def plot(res, models):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"none": "#52514e", "oracle": "#8a8984", "random": "#e87ba4", "mlp_kd": "#2a78d6", "raw_conv": "#eda100", "lgbm": "#eb6834",
           "deeplob": "#1baf7a"}
    lab = {"none": "no model (quote both sides)", "oracle": "perfect predictor", "random": "random side (control)", "mlp_kd": "feature MLP, distilled",
           "raw_conv": "mini-DeepLOB, distilled", "lgbm": "LightGBM", "deeplob": "DeepLOB"}
    import os
    poster = bool(os.environ.get("POSTER"))
    fig, axes = plt.subplots(1, 2, figsize=(13, 2.85) if poster else (12, 4.4), dpi=200, sharey=False)
    for ax, q in zip(axes, ("front", "back")):
        for m in models:
            rr = sorted([r for r in res["oos"]["rows"] if r["model"] == m and r["queue"] == q and r["rebate_c"] == 0.0],
                        key=lambda r: r["infra_ms"])
            ax.plot([r["infra_ms"] for r in rr], [r["pnl_usd_per_day"] for r in rr], color=col[m], lw=2,
                    ls="--" if m in ("oracle", "none", "random") else "-", label=lab[m], marker="o", ms=3)
        ax.axhline(0, color="#52514e", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("Own infrastructure latency, ms")
        ax.set_title(f"({'a' if q == 'front' else 'b'}) {'front of queue (optimistic)' if q == 'front' else 'back of queue (pessimistic)'}",
                     loc="left", fontsize=10)
        ax.yaxis.grid(True, color="#e4e3df", lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("PnL, $ per day per 100-share lot")
    if poster:
        axes[1].legend(frameon=False, fontsize=7, loc="center right", bbox_to_anchor=(1.0, 0.45))
        fig.tight_layout()
        out = config.REPO / "poster" / "figures" / "pnl.png"
    else:
        axes[1].legend(frameon=False, fontsize=7.5)
        fig.text(0.01, 0.005, "Untouched days (Dec 16-18 2025, Jun 12 2026), QQQ+PYPL+NVDA summed, no rebate. Fills from real "
                 "displayed trades, marked out at the mid 1 s later; 1 lot, no inventory, non-reactive. Thresholds chosen on "
                 "Dec 11.", fontsize=7, color="#8a8984")
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        out = OUT / "pnl.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    replot() if "--plot" in sys.argv else main()
