"""Optimised batch-1 CPU latency for DeepLOB, so the student comparison is fair to the teacher.

The baseline 1.76 ms is PyTorch eager on one CPU thread. Here the same paper-size DeepLOB (61.6k params) runs in the
fastest CPU runtimes we have: ONNX Runtime (all graph optimisations, 1/2/4/8 threads), ONNX Runtime with dynamic
int8 weights, and torch.compile (inductor). Latency does not depend on weight values, so random weights are used
(as in latency.py); the ONNX output is checked against PyTorch.

    python code/models/latency_deeplob_opt.py      -> merges into results/latency/latency.json["deeplob"]
"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from models.latency import timeit, OUT  # noqa: E402


def main(n=3000):
    import torch
    import onnxruntime as ort
    sys.path.insert(0, str(config.REPO / "deeplob_reproduction"))
    from deeplob import DeepLOB
    torch.manual_seed(0)
    m = DeepLOB(n_out=3, variant="paper").eval()
    x = torch.randn(1, 1, 100, 40)
    xn = x.numpy()
    res = {}
    tmp = Path(tempfile.mkdtemp())
    f32 = tmp / "deeplob.onnx"
    torch.onnx.export(m, (x,), str(f32), input_names=["x"], output_names=["y"], opset_version=17, dynamo=False)
    with torch.inference_mode():
        ref = m(x).numpy()
    from onnxruntime.quantization import quantize_dynamic, QuantType
    i8 = tmp / "deeplob_int8.onnx"
    quantize_dynamic(str(f32), str(i8), weight_type=QuantType.QInt8)
    for tag, path in (("onnx", f32), ("onnx_int8", i8)):
        for th in (1, 2, 4, 8):
            so = ort.SessionOptions()
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            so.intra_op_num_threads = th
            so.inter_op_num_threads = 1
            s = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
            out = s.run(None, {"x": xn})[0]
            r = timeit(lambda: s.run(None, {"x": xn}), n)
            r["max_abs_diff_vs_torch"] = float(np.abs(out - ref).max())
            res[f"cpu{th}_{tag}"] = r
            print(f"{tag:10s} threads {th}: p50 {r['p50']:7.1f} us  p99 {r['p99']:7.1f} us  |diff| {r['max_abs_diff_vs_torch']:.2e}", flush=True)
    torch.set_num_threads(1)
    try:
        mc = torch.compile(m, mode="max-autotune-no-cudagraphs")
        with torch.inference_mode():
            r = timeit(lambda: mc(x), n, warmup=300)
        res["cpu1_torch_compile"] = r
        print(f"torch.compile threads 1: p50 {r['p50']:7.1f} us", flush=True)
    except Exception as e:  # inductor needs a C++ toolchain; record the failure rather than stop
        print("torch.compile failed:", repr(e)[:200])
    best = min((v["p50"], k) for k, v in res.items())
    res["best_cpu_optimised"] = dict(config=best[1], p50=best[0])
    print("best:", best)
    path = OUT / "latency.json"
    d = json.loads(path.read_text())
    d["deeplob"].update(res)
    path.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    main()
