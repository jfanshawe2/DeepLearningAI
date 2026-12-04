"""B. Int8 quantisation of the students: post-training (PTQ) and quantisation-aware training (QAT), plus
real batch-1 latency of float32 vs int8 in plain C (code/runtime), for the dense and the pruned students.

Scheme (matches the C kernel exactly): weights symmetric int8 per output channel (scale = max|w| / 127);
layer inputs symmetric int8 per tensor with a fixed scale = 99.99th percentile of |input| / 127, measured on
100k training rows (calibration never touches the validation, test or out-of-sample days); int32
accumulation; biases and the symbol embedding stay float. QAT: fine-tune the float student 3 epochs at
lr 1e-4 with fake-quantised weights and inputs (straight-through estimator), same distillation target,
epoch chosen by validation loss; 3 seeds (data order). HGQ (per-weight learned bit-widths) is the stretch
goal in research/H1 and is not implemented here.

    python code/compress/quant.py --arch mlp
    python code/compress/quant.py --arch raw_conv
    python code/compress/quant.py --c-baselines      # C latency of the float students only (fast)

Outputs: results/quant/<arch>.json and results/runtime/c_latency.json.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from compress.common import best_variant, kd_target, load, log, make, scores, train  # noqa: E402

OUT = config.RESULTS_DIR / "quant"
RT = config.RESULTS_DIR / "runtime"
STUDENTS = config.DATA_DIR / "students"


class QWrap(nn.Module):
    """Fake-quantised Linear / Conv1d: int8 per-channel weights, int8 per-tensor input with fixed scale."""

    def __init__(self, mod):
        super().__init__()
        self.mod = mod
        self.register_buffer("s_in", torch.tensor(1.0))
        self.calibrating = False
        self.samples = []

    def forward(self, x):
        if self.calibrating:
            self.samples.append(x.detach().abs().flatten()[::7])
            return self.mod(x)
        w = self.mod.weight
        sw = (w.detach().abs().flatten(1).amax(1) / 127).clamp(min=1e-12)
        wq = torch.fake_quantize_per_channel_affine(w, sw, torch.zeros_like(sw, dtype=torch.int32), 0, -127, 127)
        xq = torch.fake_quantize_per_tensor_affine(x, float(self.s_in), 0, -127, 127)
        if isinstance(self.mod, nn.Conv1d):
            return F.conv1d(xq, wq, self.mod.bias)
        return F.linear(xq, wq, self.mod.bias)

    def finish_calibration(self):
        v = torch.cat(self.samples)
        self.s_in.fill_(float(torch.quantile(v[torch.randperm(len(v))[:1_000_000]], 0.9999)) / 127 + 1e-12)
        self.samples, self.calibrating = [], False


def wrap(model, arch):
    m = copy.deepcopy(model)
    seqs = [(m.net, [0, 2, 4])] + ([(m.conv, [0, 2])] if arch == "raw_conv" else [])
    for seq, idx in seqs:
        for i in idx:
            seq[i] = QWrap(seq[i])
    return m


def calibrate(qm, arch, D, n=100_000):
    from compress.common import fwd
    qs = [mod for mod in qm.modules() if isinstance(mod, QWrap)]
    for q in qs:
        q.calibrating = True
    X, R, S, _ = D["train"]
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(X), generator=g)[:n]
    with torch.no_grad():
        for i in range(0, n, 20_000):
            j = idx[i:i + 20_000]
            fwd(qm, arch, X[j], None if R is None else R[j], S[j])
    for q in qs:
        q.finish_calibration()
    return qm


def student_file(arch):
    var, _, _ = best_variant(arch)
    if arch == "mlp":
        return STUDENTS / ("mlp_small_direct.pt" if var == "direct" else f"mlp_small_{var}.pt"), var
    return STUDENTS / f"student_raw_conv_{var}.pt", var


def load_student(arch, n_feat, n_sym, pruned=False):
    if pruned:
        f = STUDENTS / f"pruned_{arch}.pt"
        if not f.exists():
            return None, None
        d = torch.load(f)
        w = d["widths"]
        m = make(arch, n_feat, n_sym, widths=tuple(w) if arch == "mlp" else (w[1], w[2], w[3]))
        m.load_state_dict(d["state"])
        return m.eval(), f"pruned {w}"
    f, var = student_file(arch)
    m = make(arch, n_feat, n_sym)
    m.load_state_dict(torch.load(f))
    return m.eval(), var


def run(arch, threads, seeds=(0, 1, 2)):
    from runtime.bench import c_latency
    torch.set_num_threads(threads)
    D, n_feat, n_sym = load(arch)
    tgt, _ = kd_target(arch, D["train"][3])
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"arch": arch}
    for tag, pruned in (("dense", False), ("pruned", True)):
        fm, desc = load_student(arch, n_feat, n_sym, pruned)
        if fm is None:
            continue
        r = {"model": desc, "params": sum(p.numel() for p in fm.parameters()), "float": scores(fm, arch, D)}
        r["float"]["c"] = c_latency(fm, arch, D["test"], quant=False)
        ptq = calibrate(wrap(fm, arch), arch, D).eval()
        r["ptq"] = scores(ptq, arch, D)
        r["ptq"]["c"] = c_latency(ptq, arch, D["test"], quant=True)
        r["qat"] = []
        for seed in seeds:
            q = calibrate(wrap(fm, arch), arch, D)
            train(q, arch, D, tgt, epochs=3, lr=1e-4, patience=2, seed=seed)
            q.eval()
            row = dict(seed=seed, **scores(q, arch, D))
            if seed == seeds[0]:
                row["c"] = c_latency(q, arch, D["test"], quant=True)
            r["qat"].append(row)
        res[tag] = r
        f, p, qa = r["float"], r["ptq"], r["qat"][0]
        log(f"{arch} {tag} ({desc}, {r['params']:,} params): test acc float {f['test']['acc']:.4f} "
            f"ptq {p['test']['acc']:.4f} qat {np.mean([x['test']['acc'] for x in r['qat']]):.4f} | C p50 "
            f"float {f['c']['p50_ns']:.0f} ns int8 {qa['c']['p50_ns']:.0f} ns | C/PyTorch agreement "
            f"{qa['c']['decision_agreement']:.4f}")
    (OUT / f"{arch}.json").write_text(json.dumps(res, indent=1))


def c_baselines(threads):
    """C float latency of every saved student (dense), for the simulator and cascade."""
    from runtime.bench import c_latency
    torch.set_num_threads(threads)
    RT.mkdir(parents=True, exist_ok=True)
    out = {}
    for arch in ("mlp", "raw_conv"):
        D, n_feat, n_sym = load(arch, with_oos=False)
        m, desc = load_student(arch, n_feat, n_sym)
        out[arch] = dict(model=desc, **c_latency(m, arch, D["test"]))
        log(arch, out[arch])
    (RT / "c_latency.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mlp", "raw_conv"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--c-baselines", action="store_true")
    a = ap.parse_args()
    c_baselines(a.threads) if a.c_baselines else run(a.arch, a.threads)


if __name__ == "__main__":
    main()
