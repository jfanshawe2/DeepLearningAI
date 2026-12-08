"""Data for the three-act trading demo (demo/trading.html), from the real PnL backtest (code/sim/pnl_backtest.py).

Act 1  the naive market maker: quote 1 lot at the best bid and ask, always (it loses money)
Act 2  add a model that pulls the quote about to be run over; each model acts after its own inference latency
       (Feature MLP 0.5 us, Mini-DeepLOB 1.5 us, LightGBM 27 us, DeepLOB 1.76 ms) + 10 us infrastructure
Act 3  the race: every strategy with the one rule that matters (quote only when the spread is >= 2 ticks), then the
       full-sample result (4 untouched days, paired block-bootstrap 95% CIs)

Same simulator and settings as the backtest: front-of-queue fills from real displayed trades, 1 s mark-out, no
rebate, untouched days only. A 2-minute QQQ window is chosen to be REPRESENTATIVE, not the best one: among the
windows whose ordering matches the 4-day result, the one with the median model PnL; the page states how often that
ordering occurs across all windows.

    python demo/build_trading_demo.py      -> demo/trading_data_real.js (git-ignored: Nasdaq data licence)
"""
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "code"))
sys.path.insert(0, str(REPO / "code" / "sim"))
import config  # noqa: E402
import pnl_backtest as pb  # noqa: E402

OUT = Path(__file__).resolve().parent / "trading_data_real.js"
SYM = "QQQ"
W_NS = 120 * 10**9
STEP_NS = 30 * 10**9
INFRA_MS = 0.01
DAYS = ["2025-12-16", "2025-12-17", "2025-12-18"]   # Jun 12 is left out: it carries most of the 4-day profit
ACT2 = ["none", "mlp_kd", "raw_conv", "lgbm", "deeplob"]
ACT3 = ["none", "random", "mlp_kd", "raw_conv", "lgbm", "deeplob_opt", "deeplob"]
LABEL = {"none": "No model", "random": "Random side", "mlp_kd": "Feature MLP", "raw_conv": "Mini-DeepLOB",
         "lgbm": "LightGBM", "deeplob": "DeepLOB", "deeplob_opt": "DeepLOB (ONNX)"}
COLOR = {"none": "#8a8984", "random": "#c9c8c2", "mlp_kd": "#2a78d6", "raw_conv": "#eda100", "lgbm": "#3a9e6e",
         "deeplob": "#e5484d", "deeplob_opt": "#f19a9d"}


def decisions(m, ts, P, lat, mask, theta=0.0):
    if m == "none":
        return np.zeros(0, np.int64), np.zeros(0, np.int8)
    p = P[m][mask]
    dv = np.where(p > 0.5 + theta, 1, np.where(p < 0.5 - theta, -1, 0)).astype(np.int8)
    return ts + int(round((lat[m] + INFRA_MS) * 1e6)), dv


def sim_record(B, lo, hi, dt_, dv, t0, t1, min_spread):
    """Pure-Python copy of pb.simulate (front of queue, no filters other than the spread rule) that also records
    every fill: (time ns, side +1 sell / -1 buy, price, PnL cents per share at the 1 s mark-out)."""
    t, bid, ask, bsz, asz = B["t"][lo:hi], B["bid"][lo:hi], B["ask"][lo:hi], B["bsz"][lo:hi], B["asz"][lo:hi]
    cumb, cums, mid_h = B["cumb"][lo:hi], B["cums"][lo:hi], B["mid_h"][lo:hi]
    ok_q = (ask - bid) >= min_spread
    n, m = len(t), len(dt_)
    j, d = 0, 0
    my_a = my_b = -1
    qa = qb = 0
    prev_a = prev_b = -1
    fills, total = [], 0.0
    for k in range(1, n):
        tk, a, b = t[k - 1], ask[k - 1], bid[k - 1]
        new_a, new_b = a != prev_a, b != prev_b
        prev_a, prev_b = a, b
        if tk < t0 or tk > t1:
            my_a = my_b = -1
            continue
        while j < m and dt_[j] <= tk:
            d = dv[j]
            j += 1
        ok = ok_q[k - 1]
        ask_on, bid_on = d != 1 and ok, d != -1 and ok
        if ask_on:
            if my_a != a:
                qa = 0 if new_a else asz[k - 1]
                my_a = a
        else:
            my_a = -1
        if bid_on:
            if my_b != b:
                qb = 0 if new_b else bsz[k - 1]
                my_b = b
        else:
            my_b = -1
        bv, sv = cumb[k] - cumb[k - 1], cums[k] - cums[k - 1]
        if ask_on and bv > 0:
            if bv > qa:
                v = float(a - mid_h[k])
                fills.append((int(t[k]), 1, int(a), v))
                total += v
                qa = asz[k] if ask[k] == a else 0
            else:
                qa -= bv
        if bid_on and sv > 0:
            if sv > qb:
                v = float(mid_h[k] - b)
                fills.append((int(t[k]), -1, int(b), v))
                total += v
                qb = bsz[k] if bid[k] == b else 0
            else:
                qb -= sv
    return fills, total


def main():
    rows, P = pb.split_data("oos")
    lat = pb.latencies_ms()
    L = json.loads((config.RESULTS_DIR / "latency" / "latency.json").read_text())["deeplob"]["best_cpu_optimised"]
    lat["deeplob_opt"] = L["p50"] / 1e3
    P["deeplob_opt"] = P["deeplob"]
    sid = config.CANDIDATES.index(SYM)
    cands = []
    books = {}
    for day in DAYS:
        mask = ((rows["day"] == day) & (rows["sym"] == sid)).to_numpy()
        ts = rows["ts"].to_numpy()[mask]
        B = pb.book(day, SYM)
        books[day] = (B, mask, ts)
        blk = np.zeros(len(B["t"]), np.int64)
        dec = {m: decisions(m, ts, P, lat, mask) for m in set(ACT2 + ACT3)}
        start, end = max(int(ts[0]), 10 * 3600 * 10**9), min(int(ts[-1]), int(15.5 * 3600 * 10**9)) - W_NS
        for t0 in range(start, end, STEP_NS):
            t1 = t0 + W_NS
            lo = max(int(np.searchsorted(B["t"], t0 - 10**9)), 0)
            hi = int(np.searchsorted(B["t"], t1 + 2 * 10**9))
            sl = {k: B[k][lo:hi] for k in ("t", "bid", "ask", "bsz", "asz", "cumb", "cums", "mid_h")}
            r = {}
            for act, ms, strat in (("a2", 1, ACT2), ("a3", 2, ACT3)):
                okq = (sl["ask"] - sl["bid"]) >= ms
                for m in strat:
                    dt_, dv = dec[m]
                    out = pb.simulate(sl["t"], sl["bid"], sl["ask"], sl["bsz"], sl["asz"], sl["cumb"], sl["cums"], sl["mid_h"],
                                      dt_, dv, t0, t1, False, 0.0, okq, pb.NO_Q, blk[:hi - lo], np.zeros(1))
                    r[f"{act}/{m}"] = out[2]
            cands.append((day, t0, r))
        print(f"{day}: {len(cands)} windows so far", flush=True)

    def ordering_ok(r):
        s = [r[f"a3/{m}"] for m in ("mlp_kd", "raw_conv")]
        return (r["a2/none"] < 0 and min(r["a2/mlp_kd"], r["a2/raw_conv"]) > r["a2/deeplob"]
                and r["a3/none"] < 0 and min(s) > 0 and min(s) > r["a3/deeplob"] and min(s) > r["a3/random"])
    good = [c for c in cands if ordering_ok(c[2])]
    def share(a, b):   # share of windows where a beats b, among windows where they differ
        d = np.array([a(c[2]) - b(c[2]) for c in cands])
        return float(np.mean(d[d != 0] > 0)), int((d != 0).sum())
    stud = lambda r: (r["a3/mlp_kd"] + r["a3/raw_conv"]) / 2   # noqa: E731
    sb_d, n1 = share(stud, lambda r: r["a3/deeplob"])
    sb_r, n2 = share(stud, lambda r: r["a3/random"])
    st2, n3 = share(lambda r: (r["a2/mlp_kd"] + r["a2/raw_conv"]) / 2, lambda r: r["a2/deeplob"])
    stats = dict(n_windows=len(cands), n_match=len(good), days=DAYS,
                 none_loses_base=float(np.mean([c[2]["a2/none"] < 0 for c in cands])),
                 students_beat_deeplob_base=st2, students_beat_deeplob_rule=sb_d, students_beat_random_rule=sb_r,
                 n_differ=[n3, n1, n2])
    good.sort(key=lambda c: np.mean([c[2][f"a3/{m}"] for m in ("mlp_kd", "raw_conv")]))
    day, t0, r = good[len(good) // 2]
    t1 = t0 + W_NS
    B, mask, ts = books[day]
    lo, hi = int(np.searchsorted(B["t"], t0 - 10**9)), int(np.searchsorted(B["t"], t1 + 2 * 10**9))
    fills = {}
    for act, ms, strat in (("a2", 1, ACT2), ("a3", 2, ACT3)):
        for m in strat:
            dt_, dv = decisions(m, ts, P, lat, mask)
            f, tot = sim_record(B, lo, hi, dt_, dv, t0, t1, ms)
            assert abs(tot - r[f"{act}/{m}"]) < 1e-6, (act, m, tot, r[f"{act}/{m}"])
            fills[f"{act}/{m}"] = [[round((x[0] - t0) / 1e6, 3), x[1], x[2], round(x[3], 2)] for x in f]
    # price path: best bid / ask at every change inside the window
    tt, bb, aa = B["t"][lo:hi], B["bid"][lo:hi], B["ask"][lo:hi]
    ch = np.r_[True, (np.diff(bb) != 0) | (np.diff(aa) != 0)]
    keep = ch & (tt >= t0) & (tt <= t1)
    price = [[round((x - t0) / 1e6, 3), int(b_), int(a_)] for x, b_, a_ in zip(tt[keep], bb[keep], aa[keep])]
    # how often the next move comes before each model's decision lands (decision rows in the window)
    from data import features_event as fe
    dtn = fe.load([day], [SYM])["dt_next_ms"].to_numpy()
    w = (ts >= t0) & (ts < t1)
    too_late = {m: float(np.mean(dtn[w] < lat[m] + INFRA_MS)) for m in ("mlp_kd", "raw_conv", "lgbm", "deeplob", "deeplob_opt")}
    # full-sample results (4 untouched days): base case and the 2-tick rule with bootstrap CIs
    ab = json.loads((config.RESULTS_DIR / "pnl" / "metrics_ablation.json").read_text())
    bs = json.loads((config.RESULTS_DIR / "pnl" / "bootstrap.json").read_text())["front/all4"]
    base = {m: next(x["pnl_usd_per_day"] for x in ab["oos"]["rows"] if x["model"] == m and x["queue"] == "front"
                    and x["stage"] == "base") for m in ("none", "random", "mlp_kd", "raw_conv", "lgbm", "deeplob")}
    rule = {m: dict(mean=bs[m]["mean"], lo=bs[m]["lo"], hi=bs[m]["hi"]) for m in ACT3}
    hh, mm = t0 // 3_600_000_000_000, (t0 // 60_000_000_000) % 60
    data = dict(symbol=SYM, day=day, start=f"{hh:02d}:{mm:02d}", window_s=W_NS / 1e9, infra_ms=INFRA_MS,
                labels=LABEL, colors=COLOR, latency_ms={m: lat[m] for m in LABEL}, price=price, fills=fills,
                totals={k: v for k, v in r.items()}, too_late=too_late, window_stats=stats,
                full=dict(base=base, rule=rule, n_days=4))
    OUT.write_text("window.TRADE_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print(f"wrote {OUT}: {day} {data['start']} ET, {len(price)} price changes; window stats {stats}")
    print({k: round(v, 1) for k, v in r.items()})


if __name__ == "__main__":
    main()
