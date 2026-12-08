"""B. Int8 quantisation of the students: post-training (PTQ) and quantisation-aware training (QAT), plus
real batch-1 latency of float32 vs int8 in plain C (code/runtime), for the dense and the pruned students.

Scheme (matches the C kernel exactly): weights symmetric int8 per output channel (scale = max|w| / 127);
layer inputs symmetric int8 per tensor with a fixed scale = 99.99th percentile of |input| / 127, measured on
100k training rows (calibration never touches the validation, test or out-of-sample days); int32
accumulation; biases and the symbol embedding stay float. QAT: fine-tune the float student 3 epochs at
lr 1e-4 with fake-quantised weights and inputs (straight-through estimator), same distillation target,
epoch chosen by validation loss; 3 seeds (data order). HGQ (per-weight learned bit-widths) is the stretch
goal in research/H1 and is not implemented here.
Schemes (--scheme): pt as above; pc per-input-channel scales on the first layers folded into the weights
(SmoothQuant-style); clip per-tensor, with the first layers' calibration percentile chosen from a grid on the
validation day. An ablation showed the int8 loss comes almost entirely from the first layer's input (heavy-tailed
features: median |x| 0.58, max 211), so clipping its range is what matters.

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
QMAX = 127   # symmetric integer range: 127 = int8; set to 7 for int4 (accuracy experiments only, no C kernel)


def fq(x, s, dim=None):
    """Symmetric int8 fake quantisation with a straight-through gradient (works on CPU and the Apple GPU,
    where torch.fake_quantize_* is not implemented). s: scalar, or a vector of scales along `dim`."""
    if dim is not None:
        shape = [1] * x.dim()
        shape[dim] = -1
        s = s.view(shape)
    q = torch.clamp(torch.round(x / s), -QMAX, QMAX) * s
    return x + (q - x).detach()


class QWrap(nn.Module):
    """Fake-quantised Linear / Conv1d: int8 per-channel weights, int8 input with a fixed scale.
    pc=False: one input scale per tensor. pc=True (first layers): one scale per input channel, folded into the
    weights before they are quantised (SmoothQuant-style; same cost at inference, see student_bench.c)."""

    def __init__(self, mod, pc=False, pct=0.9999):
        super().__init__()
        self.mod, self.pc, self.pct = mod, pc, pct   # pct: calibration percentile of |input| for the scale
        n_in = mod.in_features if isinstance(mod, nn.Linear) else mod.in_channels
        self.register_buffer("s_in", torch.ones(n_in) if pc else torch.tensor(1.0))
        self.calibrating = False
        self.samples = []

    def forward(self, x):
        if self.calibrating:
            if self.pc:   # keep per-channel samples: (rows, channels)
                xs = x.detach().abs()
                xs = xs.transpose(1, 2).reshape(-1, xs.shape[1]) if xs.dim() == 3 else xs
                self.samples.append(xs[::7])
            else:
                self.samples.append(x.detach().abs().flatten()[::7])
            return self.mod(x)
        w = self.mod.weight
        if self.pc:
            s = self.s_in.view(1, -1, 1) if w.dim() == 3 else self.s_in.view(1, -1)
            w_eff = w * s
            sw = (w_eff.detach().abs().flatten(1).amax(1) / QMAX).clamp(min=1e-12)
            wq = fq(w_eff, sw, 0) / s
            xq = fq(x, self.s_in, 1)
        else:
            sw = (w.detach().abs().flatten(1).amax(1) / QMAX).clamp(min=1e-12)
            wq = fq(w, sw, 0)
            xq = fq(x, self.s_in)
        if isinstance(self.mod, nn.Conv1d):
            return F.conv1d(xq, wq, self.mod.bias)
        return F.linear(xq, wq, self.mod.bias)

    def finish_calibration(self):
        v = torch.cat(self.samples).cpu()       # quantile on CPU (large inputs, any device)
        if self.pc:
            v = v[torch.randperm(len(v))[:500_000]]
            self.s_in.copy_(torch.quantile(v, self.pct, dim=0) / QMAX + 1e-6)
        else:
            self.s_in.fill_(float(torch.quantile(v[torch.randperm(len(v))[:1_000_000]], self.pct)) / QMAX + 1e-12)
        self.samples, self.calibrating = [], False


def wrap(model, arch, pc=False, first_pct=0.9999):
    """pc=True: per-input-channel scales on the first layers (net.0, and conv.0 for the tiny conv).
    first_pct: calibration percentile for the first layers' input scale (lower = clip heavy tails harder)."""
    m = copy.deepcopy(model)
    seqs = [(m.net, [0, 2, 4])] + ([(m.conv, [0, 2])] if arch == "raw_conv" else [])
    for seq, idx in seqs:
        for i in idx:
            first = (seq is m.net and i == 0) or (arch == "raw_conv" and seq is m.conv and i == 0)
            seq[i] = QWrap(seq[i], pc=pc and first, pct=first_pct if first else 0.9999)
    return m.to(next(model.parameters()).device)     # the new scale buffers start on the CPU


def calibrate(qm, arch, D, n=100_000):
    from compress.common import fwd
    qs = [mod for mod in qm.modules() if isinstance(mod, QWrap)]
    for q in qs:
        q.calibrating = True
    X, R, S, _ = D["train"]
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(len(X), generator=g)[:n].to(X.device)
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
        d = torch.load(f, map_location="cpu")
        w = d["widths"]
        m = make(arch, n_feat, n_sym, widths=tuple(w) if arch == "mlp" else (w[1], w[2], w[3]), device="cpu")
        m.load_state_dict(d["state"])
        return m.eval(), f"pruned {w}"
    f, var = student_file(arch)
    m = make(arch, n_feat, n_sym, device="cpu")
    m.load_state_dict(torch.load(f, map_location="cpu"))
    return m.eval(), var


def run(arch, threads, seeds=(0, 1, 2), scheme="pt"):
    """scheme pt: per-tensor input scales everywhere (keys ptq / qat); pc: per-input-channel scales on the
    first layers (keys ptq_pc / qat_pc). Results are merged into results/quant/<arch>.json."""
    from runtime.bench import c_latency
    torch.set_num_threads(threads)
    D, n_feat, n_sym = load(arch)                 # GPU if available (fq() is device-agnostic)
    dev = D["train"][0].device
    test_cpu = tuple(None if t is None else t.cpu() for t in D["test"])

    def c_lat(m, quant):                           # the C runtime check needs a CPU copy of the model
        return c_latency(copy.deepcopy(m).cpu().eval(), arch, test_cpu, quant=quant)
    tgt, _ = kd_target(arch, D["train"][3])
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{arch}.json"
    res = json.loads(path.read_text()) if path.exists() else {"arch": arch}
    pc = scheme == "pc"
    sfx = {"pt": "", "pc": "_pc", "clip": "_clip"}[scheme]
    qmode = 2 if pc else True
    CLIP_GRID = [0.9999, 0.999, 0.995, 0.99, 0.98, 0.95, 0.9]
    for tag, pruned in (("dense", False), ("pruned", True)):
        fm, desc = load_student(arch, n_feat, n_sym, pruned)
        if fm is None:
            continue
        fm = fm.to(dev)
        r = res.get(tag) or {"model": desc, "params": sum(p.numel() for p in fm.parameters())}
        if "float" not in r:
            r["float"] = scores(fm, arch, D)
            r["float"]["c"] = c_lat(fm, False)
        pct = 0.9999
        if scheme == "clip":  # choose the first-layer clipping percentile on the VALIDATION day (PTQ val loss)
            from compress.common import val_loss
            grid = {p_: val_loss(calibrate(wrap(fm, arch, first_pct=p_), arch, D).eval(), arch, D["val"])
                    for p_ in CLIP_GRID}
            pct = min(grid, key=grid.get)
            r["clip_grid_val_loss"], r["clip_pct"] = grid, pct
            log(f"  {arch} {tag}: first-layer clip percentile chosen on validation: {pct}")
        ptq = calibrate(wrap(fm, arch, pc, first_pct=pct), arch, D).eval()
        r["ptq" + sfx] = scores(ptq, arch, D)
        r["ptq" + sfx]["c"] = c_lat(ptq, qmode)
        r["qat" + sfx] = []
        for seed in seeds:
            q = calibrate(wrap(fm, arch, pc, first_pct=pct), arch, D)
            train(q, arch, D, tgt, epochs=3, lr=1e-4, patience=2, seed=seed)
            q.eval()
            row = dict(seed=seed, **scores(q, arch, D))
            if seed == seeds[0]:
                row["c"] = c_lat(q, qmode)
            r["qat" + sfx].append(row)
        res[tag] = r
        f, p, qa = r["float"], r["ptq" + sfx], r["qat" + sfx][0]
        log(f"{arch} {tag} {scheme} ({desc}, {r['params']:,} params): test acc float {f['test']['acc']:.4f} "
            f"ptq {p['test']['acc']:.4f} qat {np.mean([x['test']['acc'] for x in r['qat' + sfx]]):.4f} | C p50 "
            f"float {f['c']['p50_ns']:.0f} ns int8 {qa['c']['p50_ns']:.0f} ns | C/PyTorch agreement "
            f"{qa['c']['decision_agreement']:.4f}")
        path.write_text(json.dumps(res, indent=1))


def c_baselines(threads):
    """C float latency of every saved student (dense), for the simulator and cascade."""
    from runtime.bench import c_latency
    torch.set_num_threads(threads)
    RT.mkdir(parents=True, exist_ok=True)
    out = {}
    for arch in ("mlp", "raw_conv"):
        D, n_feat, n_sym = load(arch, with_oos=False, device="cpu")
        m, desc = load_student(arch, n_feat, n_sym)
        out[arch] = dict(model=desc, **c_latency(m, arch, D["test"]))
        log(arch, out[arch])
    (RT / "c_latency.json").write_text(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=["mlp", "raw_conv"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--c-baselines", action="store_true")
    ap.add_argument("--scheme", choices=["pt", "pc", "clip"], default="pt",
                    help="pt: per-tensor input scales (99.99 pct); pc: per-input-channel scales on the first "
                         "layers; clip: per-tensor with the first-layer clipping percentile chosen on validation")
    a = ap.parse_args()
    c_baselines(a.threads) if a.c_baselines else run(a.arch, a.threads, scheme=a.scheme)


if __name__ == "__main__":
    main()
