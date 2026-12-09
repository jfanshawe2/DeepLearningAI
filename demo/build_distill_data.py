"""Numbers for the distillation scenes of the demo (demo/distill_intro.js), read from the committed results files.

No market data: only model-level results (accuracies, latencies, pruning curves), so demo/distill_data.js is committed.

    python demo/build_distill_data.py      -> demo/distill_data.js
"""
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
R = REPO / "results"
OUT = Path(__file__).resolve().parent / "distill_data.js"


def j(p):
    return json.loads((R / p).read_text())


# A larger case: ensemble -> student distillation of a 9M-parameter transformer on a short-horizon binary prediction market
# (separate private project; summary numbers only, as agreed with that project: IC, latency, parameter counts, recipe).
# IC = Spearman correlation of the forecast with the realised move. Test day = the student's first fully out-of-sample day.
BIG = dict(
    member_params=9_014_053, n_deep=12, n_tree=6,
    ic_1s=dict(ensemble=0.2880, student=0.2841), ic_5s=dict(ensemble=0.1693, student=0.1652),
    markets_won=[75, 85], hours_won=[22, 24], ic_1s_day2=dict(ensemble=0.271, student=0.269),
    lat_ms=dict(ensemble=1.0, student=0.3, student_note="modelled, not benchmarked"),
    ic_decay_per_ms=0.001, ic_lead=0.0037, speed_gain_ic=0.0007,
    alpha=[0.8, 0.8, 0.7, 0.5, 0.4], horizons=["1 s", "5 s", "10 s", "30 s", "60 s"],
    pruning=dict(heads_masked=16, ffn_keep=0.25, ic_change=0.0),
    int8=dict(ic_change=0.0004, cpu_fp32_ms=8.86, cpu_int8_ms=19.91),
    adapt_ic_1s=dict(none=0.3033, head=0.2928, lora=0.2815, full=0.2756),
)


def main():
    dm = j("distill_methods/metrics.json")
    dv = j("distill/metrics.json")["variants"]
    raw = j("distill_raw/metrics.json")
    mean = lambda runs: float(np.mean([r["acc"] if "acc" in r else r["test"]["acc"] for r in runs]))  # noqa: E731
    lat = j("latency/latency.json")
    cl = j("runtime/c_latency.json")
    q = j("quant/raw_conv.json")
    pr = j("prune/summary.json")["raw_conv"]
    da = j("distill_advanced/metrics.json")
    dg = j("diagnostics/metrics.json")

    def gain(arch, key, base="kd_tau1"):
        b, v = dm[f"{arch}/{base}"], dm[f"{arch}/{key}"]
        return dict(test=100 * (v["test_acc"] - b["test_acc"]), oos=100 * (v["oos_acc"] - b["oos_acc"]))
    t = {k.split("/")[1]: v for k, v in dm.items() if k.startswith("tree15/")}
    methods = [
        dict(key="kd", name="Standard distillation", verdict="helps",
             text="The student learns from 50% true labels + 50% the teacher's probabilities.",
             gains={"mlp": dict(test=100 * (mean(dv["kd_lgbm_a0.5"]["runs"]) - mean(dv["direct"]["runs"])), oos=None),
                    "raw_conv": dict(test=100 * (mean(raw["raw_conv_kd_ens"]["runs"]) - mean(raw["raw_conv_direct"]["runs"])), oos=None)},
             vs="vs training on labels alone"),
        dict(key="temp", name="Temperature", verdict="no gain",
             text="Soften the teacher's probabilities (τ > 1) to reveal how it ranks the wrong answers. With two answers there is nothing to reveal.",
             gains={"mlp": gain("mlp", "kd_tau4"), "raw_conv": gain("raw_conv", "kd_tau4")}, vs="vs standard distillation"),
        dict(key="logit", name="Logit matching", verdict="≈ same",
             text="Copy the teacher's raw score (logit) with a squared error instead of its probability.",
             gains={"mlp": gain("mlp", "logit"), "raw_conv": gain("raw_conv", "logit")}, vs="vs standard distillation"),
        dict(key="born", name="Born-again", verdict="no gain",
             text="A trained student becomes the teacher of a second student of the same size.",
             gains={"mlp": gain("mlp", "born_again_g2"), "raw_conv": gain("raw_conv", "born_again_g2")}, vs="vs standard distillation"),
        dict(key="fitnets", name="FitNets: copy the teacher's features", verdict="helps",
             text="The student's hidden layer must also predict DeepLOB's internal state (64 numbers), through a small projection.",
             gains={"raw_conv": gain("raw_conv", "fitnets_b0.1")}, vs="vs standard distillation"),
        dict(key="extra", name="Teacher-labelled extra data", verdict="best",
             text="1.8M more book updates that have no label in the training set: the teacher labels them.",
             gains={"mlp": gain("mlp", "extra_data"), "raw_conv": gain("raw_conv", "extra_data")}, vs="vs standard distillation"),
        dict(key="tree", name="Distil into small trees", verdict="no gain",
             text="The student is a small tree ensemble (15 leaves) trained on the soft labels instead of the hard ones.",
             gains={"tree": dict(test=100 * (t["soft_ens"]["test_acc"] - t["hard"]["test_acc"]),
                                 oos=100 * (t["soft_ens"]["oos_acc"] - t["hard"]["oos_acc"]))}, vs="soft vs hard labels"),
        dict(key="latency", name="Latency-matched teacher", verdict="small gain",
             text="The teacher is trained on the move a model acting 1 ms late actually faces; the student copies it.",
             gains={"mlp": gain("mlp", "latency1ms_kd_L_lgbm", "latency1ms_std"),
                    "raw_conv": gain("raw_conv", "latency1ms_kd_L_lgbm", "latency1ms_std")}, vs="vs a student trained the usual way, scored at 1 ms"),
    ]
    curve = lambda arm: [[1 - c["sparsity"], float(np.mean(c["test_acc"]))] for c in pr[arm]["curve"]]  # noqa: E731
    sw = da["weights/raw_conv"]["super_weights"]["curve"]
    data = dict(
        models=dict(deeplob=dict(params=61555, latency_us=lat["deeplob"]["cpu1_eager"]["p50"], acc=0.6632),
                    lgbm=dict(latency_us=lat["lgbm"]["cpu1_python_predict"]["p50"], acc=0.6629),
                    mlp=dict(params=4654, latency_us=cl["mlp"]["p50_ns"] / 1e3, acc_alone=mean(dv["direct"]["runs"]),
                             acc_kd=mean(dv["kd_lgbm_a0.5"]["runs"])),
                    raw_conv=dict(params=8414, latency_us=cl["raw_conv"]["p50_ns"] / 1e3, acc_alone=mean(raw["raw_conv_direct"]["runs"]),
                                  acc_kd=mean(raw["raw_conv_kd_ens"]["runs"]), acc_extra=dm["raw_conv/extra_data"]["test_acc"])),
        methods=methods,
        toy=dg["toy"],
        three_class={a: {task: {m: da[f"three_class/{a}/{task}/{m}"]["test_acc"] for m in ("direct", "kd_tau1", "kd_tau4", "logit")}
                         for task in ("binary", "3class")} for a in ("mlp", "raw_conv")},
        prune=dict(dense=pr["dense"]["test_acc"], ticket=curve("imp_unstructured"), fresh=curve("random_reinit")),
        quant=dict(float_ns=q["dense"]["float"]["c"]["p50_ns"], int8_ns=q["dense"]["qat_clip"][0]["c"]["p50_ns"],
                   pruned_int8_ns=q["pruned"]["qat_clip"][0]["c"]["p50_ns"], acc_float=q["dense"]["float"]["test"]["acc"],
                   acc_int8=float(np.mean([x["test"]["acc"] for x in q["dense"]["qat_clip"]]))),
        super_weights=dict(base=da["weights/raw_conv"]["val_base"]["acc"], curve=sw),
        big=BIG,
        nasdaq_speed=dict(share_moves_within_1ms=0.35, acc_within_1ms=dg["errors"]["time to next move"]["< 1 ms"]["raw_conv"],
                          pnl_rule={m: j("pnl/bootstrap.json")["front/all4"][m]["mean"] for m in ("raw_conv", "deeplob")}),
    )
    OUT.write_text("window.DISTILL_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n")
    print("wrote", OUT)
    for m in methods:
        print(m["name"], {k: round(v["test"], 3) for k, v in m["gains"].items()})


if __name__ == "__main__":
    main()
