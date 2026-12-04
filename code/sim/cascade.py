"""C. Deadline-aware cascade: the fast student acts on confident rows and defers the rest to a slower,
more accurate model, whose answer only counts if it lands before the price moves.

Same payoff as latency_sim.py (+1 correct and in time, -c wrong and in time, 0 too late; optional rival
reacting R us after the same update). For a row deferred to slow model s, the decision lands at
  t + own latency + fast latency + slow latency     (the slow model starts once the fast one has decided)
Policies, at each own-infrastructure latency:
  fast only | slow only
  threshold  defer when |P_fast(up) - 0.5| < tau; tau chosen on the validation day (classic confidence rule)
  learned    a gradient-boosted classifier predicts, from information available when the fast model answers
             (its confidence, spread, time since last move, update intensity, queue imbalance), whether
             deferring pays; fitted on the first half of the validation day, its threshold chosen on the
             second half (deadline-aware: the target already includes whether the slow answer is in time)
  oracle     per-row best of acting now or deferring (upper bound, not achievable)
Test day and out-of-sample days are scored with the settings chosen on the validation day.

Model latencies: C runtime for the students if results/runtime/c_latency.json exists (otherwise TorchScript),
LightGBM 27 us (Python call; a compiled tree would be faster), DeepLOB 1.76 ms measured on CPU.

    python code/sim/cascade.py

Outputs: results/cascade/metrics.json, results/cascade/cascade.png (test day) and cascade_oos.png.
"""
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from compress.common import OOS_DAYS, best_variant  # noqa: E402
from data import features_event as fe  # noqa: E402

PRED, OOS = config.DATA_DIR / "predictions", config.DATA_DIR / "predictions_oos"
OUT = config.RESULTS_DIR / "cascade"
INFRA_MS = [0.001, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
COST, RIVAL_MS = 0.5, 0.05
DEFER_FEATS = ["spread", "since_move", "upd_10ms", "upd_100ms", "moves_1s", "qi1", "micro_dev"]


def latencies():
    lat = json.loads((config.RESULTS_DIR / "latency" / "latency.json").read_text())
    ms = {"fast": lat["mlp_small"]["cpu1_torchscript"]["p50"] / 1e3,
          "raw_conv": lat["student_raw_conv"]["cpu1_torchscript"]["p50"] / 1e3,
          "lgbm": lat["lgbm"]["cpu1_python_predict"]["p50"] / 1e3,
          "deeplob": lat["deeplob"]["cpu1_eager"]["p50"] / 1e3}
    src = "TorchScript"
    c = config.RESULTS_DIR / "runtime" / "c_latency.json"
    if c.exists():
        cl = json.loads(c.read_text())
        ms["fast"], ms["raw_conv"] = cl["mlp"]["p50_ns"] / 1e6, cl["raw_conv"]["p50_ns"] / 1e6
        src = "C runtime"
    return ms, src


def payoff(p, y, dt, L, rival=np.inf):
    correct = (p > 0.5) == (y == 1)
    return np.where(correct, (L < np.minimum(dt, rival)).astype(float), -COST * (L < dt))


def load_split(name):
    vm, _, _ = best_variant("mlp")
    vr, _, _ = best_variant("raw_conv")
    fast_key = "mlp_small_direct" if vm == "direct" else f"mlp_small_{vm}"
    if name == "val":
        df = fe.load(config.SPLIT["val"], config.SYMBOLS)
        p = {"fast": np.load(PRED / f"{fast_key}_val.npy"),
             "raw_conv": np.load(PRED / f"student_raw_conv_{vr}_val.npy"),
             "lgbm": np.load(config.DATA_DIR / "teachers" / "lgbm_val.npy"),
             "deeplob": np.load(config.DATA_DIR / "deeplob_itch" / "p_up_val_seed0.npy")}
    elif name == "test":
        df = fe.load(config.SPLIT["test"], config.SYMBOLS)
        p = {"fast": np.load(PRED / f"{fast_key}_test.npy"),
             "raw_conv": np.load(PRED / f"student_raw_conv_{vr}_test.npy"),
             "lgbm": np.load(PRED / "lgbm_test.npy"),
             "deeplob": np.load(config.DATA_DIR / "deeplob_itch" / "p_up_test_seed0.npy")}
    else:
        df = fe.load(OOS_DAYS, config.SYMBOLS)
        fk = fast_key if (OOS / f"{fast_key}_test.npy").exists() else "mlp_small_kd_lgbm_a0.5"  # score_oos default
        p = {"fast": np.load(OOS / f"{fk}_test.npy"),
             "raw_conv": np.load(OOS / f"student_raw_conv_{vr}_test.npy"),
             "lgbm": np.load(OOS / "lgbm_test.npy"),
             "deeplob": np.load(OOS / "deeplob_test.npy")}
    for k, v in p.items():
        assert len(v) == df.height, (name, k)
    Z = df.select(DEFER_FEATS).to_numpy().astype(np.float32)
    Z = np.c_[np.abs(p["fast"] - 0.5), p["fast"], Z]
    return dict(y=df["y_next"].to_numpy(), dt=df["dt_next_ms"].to_numpy().astype(np.float64), p=p, Z=Z)


def evaluate(split, slow, ms, infra, tau=None, clf=None, thr=None, rival=np.inf):
    y, dt, p = split["y"], split["dt"], split["p"]
    pf = payoff(p["fast"], y, dt, infra + ms["fast"], rival)
    pd = payoff(p[slow], y, dt, infra + ms["fast"] + ms[slow], rival)
    ps = payoff(p[slow], y, dt, infra + ms[slow], rival)
    r = {"fast": pf.mean(), "slow": ps.mean(), "oracle": np.maximum(pf, pd).mean()}
    if tau is not None:
        d = np.abs(p["fast"] - 0.5) < tau
        r["threshold"], r["threshold_defer_share"] = np.where(d, pd, pf).mean(), d.mean()
    if clf is not None:
        d = clf.predict_proba(split["Z"])[:, 1] >= thr
        r["learned"], r["learned_defer_share"] = np.where(d, pd, pf).mean(), d.mean()
    return {k: float(1000 * v) if not k.endswith("share") else float(v) for k, v in r.items()}


def fit_policies(val, slow, ms, infra, rival):
    from sklearn.ensemble import HistGradientBoostingClassifier
    y, dt, p = val["y"], val["dt"], val["p"]
    pf = payoff(p["fast"], y, dt, infra + ms["fast"], rival)
    pd = payoff(p[slow], y, dt, infra + ms["fast"] + ms[slow], rival)
    taus = np.linspace(0, 0.5, 51)
    conf = np.abs(p["fast"] - 0.5)
    tau = float(taus[np.argmax([np.where(conf < t, pd, pf).mean() for t in taus])])
    n = len(y)
    a, b = slice(0, n // 2), slice(n // 2, n)             # first / second half of the validation day
    gain = pd - pf
    if (gain[a] != 0).sum() < 100:
        return tau, None, None
    clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.1, max_leaf_nodes=31, random_state=0)
    clf.fit(val["Z"][a], (gain[a] > 0).astype(int), sample_weight=np.abs(gain[a]) + 1e-3)
    q = clf.predict_proba(val["Z"][b])[:, 1]
    thrs = np.linspace(0.05, 0.95, 37)
    thr = float(thrs[np.argmax([np.where(q >= t, pd[b], pf[b]).mean() for t in thrs])])
    return tau, clf, thr


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    ms, src = latencies()
    splits = {k: load_split(k) for k in ("val", "test", "oos") if k != "oos" or (OOS / "deeplob_test.npy").exists()}
    res = dict(model_latency_ms=ms, latency_source=src, cost=COST, infra_ms=INFRA_MS, results={})
    for rival_name, rival in (("no_rival", np.inf), ("rival_50us", RIVAL_MS)):
        res["results"][rival_name] = {}
        for slow in ("raw_conv", "lgbm", "deeplob"):
            rows = []
            for infra in INFRA_MS:
                tau, clf, thr = fit_policies(splits["val"], slow, ms, infra, rival)
                row = dict(infra_ms=infra, tau=tau, learned_threshold=thr)
                for k, sp in splits.items():
                    row[k] = evaluate(sp, slow, ms, infra, tau, clf, thr, rival)
                rows.append(row)
                t = row["test"]
                print(f"{rival_name:10s} slow={slow:8s} infra {infra * 1e3:6.0f} us | test fast {t['fast']:6.1f} "
                      f"slow {t['slow']:6.1f} thr {t['threshold']:6.1f} ({t['threshold_defer_share']:.2f}) "
                      f"learned {t.get('learned', np.nan):6.1f} ({t.get('learned_defer_share', np.nan):.2f}) "
                      f"oracle {t['oracle']:6.1f}", flush=True)
            res["results"][rival_name][slow] = rows
        (OUT / "metrics.json").write_text(json.dumps(res, indent=1))
    plot(res, "test")
    if "oos" in splits:
        plot(res, "oos")


def plot(res, split):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    col = {"fast": "#2a78d6", "slow": "#eb6834", "threshold": "#1baf7a", "learned": "#eda100", "oracle": "#8a8984"}
    lab = {"fast": "fast student only", "slow": "slow model only", "threshold": "cascade: confidence threshold",
           "learned": "cascade: learned deferral", "oracle": "oracle (upper bound)"}
    slows = ["raw_conv", "lgbm", "deeplob"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3), dpi=200, sharey=True)
    for ax, slow in zip(axes, slows):
        rows = res["results"]["no_rival"][slow]
        x = [r["infra_ms"] for r in rows]
        for k in ("oracle", "slow", "fast", "threshold", "learned"):
            y = [r[split].get(k, np.nan) for r in rows]
            ax.plot(x, y, color=col[k], lw=2, ls="--" if k == "oracle" else "-", label=lab[k])
        ax.set_xscale("log")
        ax.set_title(f"defer to {slow} ({res['model_latency_ms'][slow] * 1e3:.1f} us)", loc="left", fontsize=10)
        ax.set_xlabel("Own infrastructure latency, ms")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("Ticks saved per 1,000 decisions")
    axes[-1].legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"Deadline-aware cascade ({'test day Dec 12' if split == 'test' else 'out-of-sample days'}; "
                 f"fast student {res['model_latency_ms']['fast'] * 1e3:.2f} us, {res['latency_source']}; "
                 "policies tuned on the validation day)", fontsize=10, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / ("cascade.png" if split == "test" else "cascade_oos.png"))


if __name__ == "__main__":
    main()
