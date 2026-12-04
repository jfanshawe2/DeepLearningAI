# Topic H2: Latency-aware model design and inference for a batch-1 CPU market maker

*2026-12-04. Scope: hardware-aware NAS, cascades and early exit, streaming inference, tiny architectures and runtimes, and their finance/HFT precedents. This file builds on B (runtimes, cache, FPGA), C (distillation and compression) and D (LOB literature) and does not repeat them. All arXiv IDs below were checked through the arXiv API (the ID returns the paper named) on 2026-12-04. "Fetched" means I also read the full text or the project page. Anything not checked is marked [unverified].*

## 1. Summary

- **Our latency budget is set by framework overhead, not by arithmetic.** The students need about 0.01-0.03 MFLOPs, which is under 1 µs of compute, yet run at 10-22 µs in TorchScript. So any method that optimises FLOPs or parameter count (most NAS, zero-cost proxies, KANs, pruning) will not move our latency unless the runtime changes as well. Latency here grows roughly with the number of operator calls (layers and branches), not with width. Hedges 2026 (FastBiNLOB) found the same: measured latency "gives a weaker relationship [than counted work] and reorders model families".
- **Cascades / deferral are the most promising adaptive method.** Two reasons:
  - Confidence routing already has an LOB precedent: LOBIN's switch/server hybrid keeps about 45% of traffic on the switch, with roughly a 3% change in error rate.
  - Our simulator already has a deadline (time to the next mid change), so we can evaluate a deadline-aware deferral rule exactly.
  - The open question is whether the slow model's edge is concentrated in the student's low-confidence cases. An oracle bound on the validation day answers this in an hour.
- **Streaming DeepLOB can be large and exact.**
  - DeepLOB z-scores prices with fixed previous-day statistics, so per-step inputs never change.
  - With cached conv columns and the LSTM prefix run in the idle time between updates, only the last ~14 positions (the right-edge receptive field of the "same"-padded convs) are on the critical path.
  - A causal retrain cuts this to 1 conv column + 1 LSTM step.
  - This is exactly the STAC-ML "Tacana" pattern NVIDIA used for its audited 4.7 µs LSTM result (2026).
  - A faster teacher would also make it a usable slow arm of a cascade.
- **NAS is mostly not worth it at our scale.** The search space (depth, width, window length, conv channels) is small enough for a measured-latency random or Bayesian search. Supernet methods (OFA, ProxylessNAS, FBNet) and zero-cost proxies add machinery for gains below our noise floor (accuracy differences of tenths of a point; proxies often do no better than parameter count).
- **Finance precedents with measured batch-1 latency are few:**
  - Hedges 2026 (FastBiNLOB): M3 Max, PyTorch eager, 1.6-2.0 ms p50.
  - MBOFormer 2026 (ETH): 7.2k-param causal transformer, 0.48 ms p50 on one M2 thread. DeepLOB measured 3.47 ms and BiN-CTABL 0.19 ms in the same benchmark.
  - LOBIN 2026 (switch cascade).
  - TIP-Search 2025 (deadline-aware model scheduling for market prediction).
  - STAC-ML.

  None of these uses distillation together with cascades or streaming on LOB data. That combination is our gap.

## 2. Candidate methods

Effects are relative to the current setup: distilled small MLP at 10.5 µs, tiny conv at 22 µs, LightGBM at 27 µs, DeepLOB at 1.76 ms (batch 1, one core, M1 Max). Effort is hours for one of us in PyTorch, including the latency measurement but not the simulator write-up.

### 2.1 Hardware / latency-aware NAS

| Method | Key paper(s) | Maturity | What it is | Expected effect for us | Effort (h) | Finance precedent |
|---|---|---|---|---|---|---|
| MnasNet | Tan et al. 2018, [1807.11626](https://arxiv.org/abs/1807.11626) | Classic | RL controller; reward = accuracy x (measured latency / target)^w | Accuracy: none beyond a grid. Latency: right idea (measured latency in the objective), but thousands of trained samples is overkill for a ~10^3-config space | 40+ | No |
| FBNet | Wu et al. 2018, [1812.03443](https://arxiv.org/abs/1812.03443) | Classic | Differentiable supernet; latency from a per-operator lookup table, added to the loss | A per-op LUT assumes latencies add up, which fails when overhead dominates (fused vs unfused ops). Little to gain on a 2-3 layer MLP | 20-30 | No |
| ProxylessNAS | Cai et al. 2018, [1812.00332](https://arxiv.org/abs/1812.00332) | Classic | Path-binarised supernet trained on the target task, latency regulariser | Same as FBNet; memory savings irrelevant at our size | 20-30 | No |
| Once-for-All | Cai et al. 2019, [1908.09791](https://arxiv.org/abs/1908.09791) | Established | Train one elastic supernet (depth/width/kernel), then pick subnets per latency target without retraining | Useful if we wanted one student per infrastructure latency. Our students train in minutes, so retraining each is cheaper than progressive shrinking | 25-40 | No |
| Latency predictors / LUTs | nn-Meter (Zhang et al., MobiSys 2021, [MSR page](https://www.microsoft.com/en-us/research/?p=748264), fetched via search); HELP [2106.08630](https://arxiv.org/abs/2106.08630); HW-NAS-Bench [2103.10584](https://arxiv.org/abs/2103.10584) | Established | Predict latency from kernels (nn-Meter detects which ops the runtime fuses), or meta-learn across devices | **Worth borrowing the idea only.** A 20-line linear model, latency ≈ a + b·(#op calls) + c·params, fitted to ~50 measured nets on the M1 Max, will likely predict our TorchScript latency within ~1 µs. Measuring directly is also cheap (5k calls ≈ 0.1 s per net) | 3-4 | No |
| MCUNet / TinyNAS | Lin et al. 2020, [2007.10319](https://arxiv.org/abs/2007.10319) | Established | Co-design: first shrink the search space to fit memory/latency limits, then one-shot NAS; TinyEngine removes interpreter overhead | The lesson that transfers is **co-design with the runtime**. TinyEngine's gain came from removing interpreter overhead, which is our bottleneck too. The NAS part is overkill for us | 6 (lessons) / 40 (full) | No |
| TabNAS | Yang et al. (Google), NeurIPS 2022, [2204.07615](https://arxiv.org/abs/2204.07615) | Established | RL NAS for MLPs on tabular data; samples that break the resource limit are rejected, not penalised in the reward | Best-matched NAS paper (MLP search space, hard resource limit). Its finding that reward shaping gives poor tabular MLPs is a useful caution. Gain over random search at ~10^3 configs is likely small | 10-15 | No |
| Zero-cost proxies | Abdelfattah et al. 2021 [2101.08134](https://arxiv.org/abs/2101.08134); NASWOT [2006.04647](https://arxiv.org/abs/2006.04647); Zen-NAS [2102.01063](https://arxiv.org/abs/2102.01063); ZiCo [2301.11300](https://arxiv.org/abs/2301.11300); NAS-Bench-Suite-Zero [2210.03230](https://arxiv.org/abs/2210.03230); survey [2307.01998](https://arxiv.org/abs/2307.01998); NEAR 2024 [2408.08776](https://arxiv.org/abs/2408.08776) | Recent / established | Score untrained nets (gradient or activation statistics) to rank architectures without training | **Not useful for us.** They were built and validated on image nets. Benchmarks (Suite-Zero, NEAR) report many proxies are no better than #params. They cannot resolve 0.1-0.3 accuracy points on noisy labels | 4-6 | No |
| Measured-latency multi-objective random / Bayesian search | (standard practice; no single paper) | Practical | Sample (depth, width, window k, conv channels, kernel); train with distillation; measure batch-1 latency; keep the Pareto front of val loss vs latency, or directly maximise simulator ticks on val | **The practical choice.** About 100-200 trials of 2-5 min each on the M1 Max fits in a day. The objective should be *simulator ticks on the validation day* at a fixed infrastructure latency, not accuracy | 6-10 | No |

### 2.2 Adaptive / conditional computation

| Method | Key paper(s) | Maturity | What it is | Expected effect for us | Effort (h) | Finance precedent |
|---|---|---|---|---|---|---|
| Two-model cascade with confidence deferral | Wisdom of Committees, Wang et al. 2020, [2012.01988](https://arxiv.org/abs/2012.01988) (cascades of off-the-shelf models beat NAS on efficiency) | Classic idea, well tested | Fast model answers when max-prob ≥ τ, else run the slow model | **Main candidate.** Confident cases go out at 10.5 µs. Deferred cases pay 10.5 µs + slow latency, and their payoff is lost if the move comes first. Gain depends on how much of the slow model's edge sits in low-confidence rows (measure an oracle bound first) | 6-10 incl. simulator | **Yes:** LOBIN [2608.02424](https://arxiv.org/abs/2608.02424) (fetched) routes order-book messages from a 4-tree in-switch random forest to a server ensemble when switch confidence < τ (τ ≈ 0.96-0.98); about 45% of traffic stays on the switch at about a 3% error-rate change |
| Optimal / post-hoc deferral | Jitkrittum et al., NeurIPS 2023, [2307.02764](https://arxiv.org/abs/2307.02764) | Recent-established | Shows confidence-only deferral is sub-optimal under **label noise** and distribution shift. The optimal rule uses an estimate of the slow model's correctness; learn a small post-hoc deferral model | Directly relevant: our labels are very noisy (accuracy ~0.66). A post-hoc rule (tiny logistic model predicting "slow right and fast wrong" from student logits plus deadline proxies such as recent event rate) should beat a plain τ | +4 on top of the cascade | No |
| Learning to defer / selective classification | Madras et al. 2017 [1711.06664](https://arxiv.org/abs/1711.06664); SelectiveNet [1901.09192](https://arxiv.org/abs/1901.09192) | Established | Train the model jointly with a reject or defer head | The simulator's existing `threshold` (abstain) is selective prediction. A three-way act / defer / abstain policy follows naturally. Joint training probably adds little over post-hoc rules | 6-8 | No |
| Early-exit networks | BranchyNet [1709.01686](https://arxiv.org/abs/1709.01686); Shallow-Deep Nets [1810.07052](https://arxiv.org/abs/1810.07052); MSDNet [1703.09844](https://arxiv.org/abs/1703.09844); anytime prediction [1708.06832](https://arxiv.org/abs/1708.06832) | Classic | Side heads inside one net; exit when confident, sharing computation | For the tiny conv: an exit head on the features-only branch skips the conv branch, a cascade without re-computation. **But** in TorchScript a data-dependent branch adds an overhead of its own, and the saving is only ~11 µs. Worth it mainly in hand-written C | 6-8 | No |
| Online / LLM cascades | Online Cascade Learning [2402.04513](https://arxiv.org/abs/2402.04513); FrugalGPT [2305.05176](https://arxiv.org/abs/2305.05176); CALM [2207.07061](https://arxiv.org/abs/2207.07061) | Recent (2022-24) | Learn the deferral policy online on a stream (imitation learning), or token-level early exit | Online cascade learning fits the non-stationarity story (update the fast model and the deferral rule on the slow model's labels during the day). Beyond a few days' scope | 15+ | No |
| Deadline-aware model scheduling | TIP-Search [2506.08026](https://arxiv.org/abs/2506.08026) (2025) | Recent | Choose among market predictors under uncertain load using conformal latency quantiles; scores **"timely accuracy"** (a correct prediction delivered late does not count) | Gives the right evaluation vocabulary and a precedent for queueing-aware dispatch. Its abstract reports large deadline-satisfaction gains on TLOB FI-2010; metric definitions not read in full | 2 (borrow the metric) | **Yes** (market prediction, FI-2010) |

### 2.3 Streaming / incremental inference

| Method | Key paper(s) | Maturity | What it is | Expected effect for us | Effort (h) | Finance precedent |
|---|---|---|---|---|---|---|
| Exact cached streaming of DeepLOB (no retrain) | Pattern from the STAC-ML Tacana suite; NVIDIA blog Apr 2026 ([fetched](https://developer.nvidia.com/blog/achieving-single-digit-microsecond-latency-inference-for-capital-markets/)): "timed inference computes only the last LSTM time step", the rest is precomputed outside the timed path | Recent (2026) application of an old idea | Cache conv outputs per time step. Between updates, run the LSTM over the part of the next window that is already known. On arrival, compute only the positions that depend on the new row | Accuracy: identical (exact). Critical path: our DeepLOB uses symmetric "same" padding (PyTorch pads 1 left / 2 right for k=4). Six (4,1) convs reach 2 steps right each, plus 2 for the (5,1) inception, so about 14 positions to recompute: ~14 LSTM steps instead of 100. **Estimate: 1.76 ms → ~0.25-0.35 ms** [estimate, not measured]. Needs ~1.5 ms of idle compute between updates; check the share of events where the gap is shorter | 8-12 | **Yes** (STAC-ML LSTM_A/B/C, GH200: 4.7 / 7.1 / 15.8 µs p99, audited per NVIDIA) |
| Causal / stateful retrain of DeepLOB | Fast WaveNet generation [1611.09482](https://arxiv.org/abs/1611.09482) (per-layer queues for dilated causal convs); Streaming KWS [2005.06720](https://arxiv.org/abs/2005.06720) (auto-conversion of conv/RNN models to streaming, latency-accuracy trade-offs on phones) | Classic (2016-20) | Retrain with left-only (causal) padding. Each update then needs 1 new column per conv layer (kept in ring buffers) and 1 LSTM step from the cached hidden state. Optionally carry the LSTM state across windows (stateful, truncated BPTT) | Critical path ~1 LSTM step + 1 column: **estimate ~20-50 µs in TorchScript** (overhead-bound), a few µs in C. Accuracy: causal padding probably costs nothing (the right-edge zero padding is an artefact); stateful training could help or hurt and must be checked on val | 10-16 | Indirect (STAC Tacana above) |
| Linear recurrences / SSMs | S4 [2111.00396](https://arxiv.org/abs/2111.00396); S5 [2208.04933](https://arxiv.org/abs/2208.04933); LRU [2303.06349](https://arxiv.org/abs/2303.06349); Mamba [2312.00752](https://arxiv.org/abs/2312.00752); minGRU/minLSTM [2410.01201](https://arxiv.org/abs/2410.01201) | Recent (2021-24) | Recurrences that train in parallel but run as a one-step state update at inference | Good for the *student* side: a tiny minGRU/LRU over the event stream gives O(1) per-update cost and unbounded context, unlike the fixed 10-update window. At our sizes (hidden 16-32) the benefit over a plain GRU cell is training speed, not inference speed. Mamba's selective scan is unnecessary below ~1k steps | 8-12 (minGRU) | No LOB precedent found |

### 2.4 Tiny architectures and runtimes for batch-1 tabular / time series

| Method | Key paper(s) | Maturity | What it is | Expected effect for us | Effort (h) | Finance precedent |
|---|---|---|---|---|---|---|
| KAN / temporal KAN | KAN [2404.19756](https://arxiv.org/abs/2404.19756); "KAN or MLP: a fairer comparison" [2407.16674](https://arxiv.org/abs/2407.16674); T-KAN [2601.02310](https://arxiv.org/abs/2601.02310) | Recent | Learnable spline activations on edges | The fair comparison finds MLPs beat KANs at matched params/FLOPs outside symbolic tasks. B-spline evaluation is slower per parameter on CPU. T-KAN (FI-2010, student work) claims FPGA suitability but reports no CPU latency. **Low priority** | 6 | Yes, weak (T-KAN) |
| Tiny causal transformer on events | MBOFormer, Schaurecker et al. (ETH) 2026, [2610.02917](https://arxiv.org/abs/2610.02917) (fetched) | Recent (2026) | 7.2k-param causal transformer over 128 level-3 (MBO) events | Benchmarks it on one M2 thread: MBOFormer 0.48 ms, TLOB-7.2k 0.30 ms, BiN-CTABL 0.19 ms, DeepLOB 3.47 ms (full window, no state reuse). An order of magnitude slower than our students at similar size, so an accuracy reference, not a latency candidate | 10-15 | **Yes** |
| Bilinear nets (TABL, BiN) | TABL [1712.00975](https://arxiv.org/abs/1712.00975); BiN [2003.00598](https://arxiv.org/abs/2003.00598) | Established | Bilinear projections over (time x feature), built explicitly for fast HFT inference | Fastest published LOB net in the MBOFormer benchmark (0.19 ms with a 10-step window). A bilinear layer over our 10x20 raw window is two small matmuls, a plausible alternative to the tiny conv with fewer operator calls | 4-6 | **Yes** |
| FastBiNLOB | Hedges 2026, [2606.25986](https://arxiv.org/abs/2606.25986) (fetched) | Recent (2026) | Axis-separable MLP mixer on a 128-step window with BiN normalisation; 366k-1.29M params | Batch-1 p50 1.6-2.0 ms (M3 Max CPU, PyTorch eager), similar to our DeepLOB. Not a latency win at our scale. Its main lesson is that **counted ops and measured latency reorder models** (CatBoost has 23x the counted work of HGB yet runs 15x faster) | n/a | **Yes** |
| Tabular-DL tricks | Piecewise-linear numerical embeddings [2203.05556](https://arxiv.org/abs/2203.05556); TabM [2410.24210](https://arxiv.org/abs/2410.24210); RTDL baselines [2106.11959](https://arxiv.org/abs/2106.11959) | Recent-established | Per-feature binned or periodic embeddings; efficient ensembles of MLPs | Piecewise-linear encoding gives MLPs tree-like thresholds and is often the biggest single MLP gain on tabular data. At inference it is a bucketize + gather (1-2 extra ops). Might close the remaining gap to LightGBM without the raw window. TabM ensembling multiplies compute; skip | 4-6 | No |
| Trees ↔ nets | NODE [1909.06312](https://arxiv.org/abs/1909.06312); soft decision tree [1711.09784](https://arxiv.org/abs/1711.09784); Hummingbird (trees → tensor ops) [2010.04804](https://arxiv.org/abs/2010.04804); lleaves ([GitHub](https://github.com/siboehm/lleaves), README benchmark: batch-1 LightGBM 52.3 µs → 9.6 µs; ONNX Runtime 11.0 µs; Treelite 28.0 µs, i7-4770) | Established | Compile or convert tree ensembles for fast batch-1 inference | **lleaves is the quickest win for the LightGBM baseline** (27 µs → probably ~5-10 µs). That makes LightGBM a fair competitor and a cheap slow arm for a cascade. Must be done for a fair comparison either way | 1-2 | LOBIN (in-switch RF) |
| Lookup-table nets | LUT-NN [2302.03213](https://arxiv.org/abs/2302.03213) | Recent (2023) | Replace matmuls with centroid lookup tables | Targets compute-bound layers; ours are overhead-bound. No gain in PyTorch | 10+ | No |
| Runtimes | TorchScript (current); ONNX Runtime; TVM [1802.04799](https://arxiv.org/abs/1802.04799); RTNeural (C++, real-time, compile-time sizes) [2106.03037](https://arxiv.org/abs/2106.03037); ANIRA [2506.12665](https://arxiv.org/abs/2506.12665); "Framework tax" [2302.06117](https://arxiv.org/abs/2302.06117); tinygrad [unverified: no paper, not benchmarked] | Established | Remove the per-op dispatcher overhead | Framework tax paper: at small sizes, framework overhead dominates and gives constant latency; static/AOT runtimes help. Expected order for our students: TorchScript ~10-20 µs > ONNX Runtime (a few µs per call, unverified for our nets) > RTNeural or hand-written C (~0.1-1 µs, estimate in B). This changes the ranking of students more than any architecture change | 2 (ORT) / 6-10 (C/RTNeural) | STAC-ML (FPGA/GPU only) |

## 3. Evaluating a cascade / deferral policy in our latency simulator

The simulator's payoff for decision *i* is +1 (correct pull before the deadline), -c (wrong pull before the deadline) or 0 (too late). The deadline is d_i = time to the next mid change, or min with a rival's time. A cascade changes *when* each decision lands, so it has to be simulated per row, not summarised by an average latency.

**Per-row arrival time.** Infrastructure latency is I. The fast model F has latency L_F; the slow model S has latency L_S.
- Act-fast rows (deferral score below θ): arrival = I + L_F, prediction = F.
- Deferred rows, sequential on one core: arrival = I + L_F + L_S, prediction = S.
- Deferred rows, S always running on a second core: arrival = I + max(L_F, L_S) + queue wait (see below).
- Optional abstain rows (confidence too low for either): payoff 0. This is the existing `threshold` argument.

The payoff then uses the same indicator as now, 1[d_i > arrival_i].

**Rules to keep the evaluation honest:**
1. **Use measured per-row latencies, not constants.** Use the p50 for the main result, and re-run with p99 draws from the latency histograms (`results/latency/latency.json`). Tail latency matters most for deferred rows.
2. **Model queueing for slow models.** Book updates can arrive faster than every 1.8 ms. Simulate S as a single-server queue on the event timestamps, with one of two policies: FIFO, or "latest-only" (drop stale requests, which is more realistic for a market maker). Deferral cuts the load, so it lowers queueing delay; this is a real benefit that a constant-latency simulator would miss. The same applies to the streaming DeepLOB's idle-time precompute.
3. **Report the full curve.** For each I in {10 µs, 100 µs, 1 ms}, plot ticks per 1,000 decisions against deferral rate (0-100%) as θ varies. Mark the θ chosen on the validation day. Also report "timely accuracy" (correct *and* on time, as in TIP-Search) and the deferral rate.
4. **Compute an oracle bound first.** Defer exactly the rows where S is right, F is wrong, and S still arrives in time. If even the oracle gains less than the seed spread (~1 tick per 1,000), stop. Also report a random-deferral baseline at the same rate.
5. **Make deferral deadline-aware.** The optimal rule defers row *i* only if E[payoff_S · 1(d_i > I+L_F+L_S) | x_i] > max(E[payoff_F · 1(d_i > I+L_F) | x_i], 0). The deadline term can be estimated from observable features available at decision time: recent event rate, time since the last mid change, spread and queue sizes. These are already in the 34 features or are trivial to add. Confidence-only deferral ignores this term, which is why Jitkrittum et al. find it sub-optimal.
6. **Select on the validation day only.** Split the validation day into two time-ordered halves:
   - Fit the post-hoc deferral model on the first half.
   - Choose θ, separately for each I, on the second half, maximising simulator ticks.
   - Freeze everything and run the test day once.
   - Use out-of-sample predictions for every model on the validation day. LightGBM's val predictions are out-of-sample; DeepLOB's val predictions are also out-of-sample (it was trained on Dec 8-10).

**Variant worth one line in the report: speculative "act then confirm".** F acts immediately on every row; S runs in the background and, if it disagrees, the pull is reversed (re-quote) when S lands. The simulator would need a cost for a reversed pull. Without one this variant is not identifiable, so mention it but do not headline it.

## 4. Recommendations: the two methods to test in the next few days

### 4.1 Well-known: deadline-aware cascade with post-hoc deferral (BranchyNet / cascade lineage; Jitkrittum et al. 2023; LOBIN 2026 precedent)

**Why.** It is the only method in this scope that can beat *both* sides of the current trade-off: student-speed latency on most rows, and a more accurate model on the rows where it matters. It needs no new training of the big models and runs on predictions we already save. It has a direct LOB precedent (LOBIN's confidence routing) and a clear theory of when plain confidence routing fails (noisy labels, our case). The simulator already has the deadline, so the result is a latency-aware finding few papers can report.

**Design.**
- **Fast arm F:** distilled small MLP (10.5 µs).
- **Slow arms S**, three options (each a separate cascade):
  1. tiny conv distilled (22 µs; fixes the "extra µs cost more than accuracy" problem if only ~20-30% of rows are deferred);
  2. LightGBM compiled with lleaves (measure; expected well under 27 µs), or the LightGBM + DeepLOB average (most accurate, val 0.677, at DeepLOB latency);
  3. DeepLOB, both the current 1.76 ms and the streaming version from 4.2 if ready.
- **Rules compared:**
  - (a) no cascade, each model alone (current table);
  - (b) confidence threshold |p_F - 0.5| < θ;
  - (c) post-hoc deferral: a logistic regression on [p_F, |p_F-0.5|, recent event rate, time since last mid change, spread], predicting 1[S correct and F wrong]. Defer when the predicted gain beats the expected loss from lateness;
  - (d) oracle;
  - (e) random deferral at the same rate.
- **Metric:** ticks per 1,000 decisions at I = 10 µs, 100 µs, 1 ms (cost c = 0.5, plus a c = 1 sensitivity check). Also timely accuracy and deferral rate. Seeds: 3 student seeds, as before.
- **Hyper-parameters:** θ and the deferral model are fit on the validation day as in section 3, rule 6: first half to fit, second half to choose θ for each I. Test once.
- **Go/no-go:** check the oracle bound in the first hour.
- **Effort:** about 1 day.

### 4.2 Recent: streaming (incremental) DeepLOB, following the STAC-ML Tacana pattern (NVIDIA 2026), with a causal minGRU/LSTM retrain variant

**Why.** DeepLOB's 1.76 ms is almost all a 100-step sequential LSTM recomputed from scratch at every update, although 99 of its 100 input rows were already seen. Caching cuts the critical path by roughly 7x with *no change in predictions*, so it costs no accuracy. A causal retrain cuts it to one step, an estimated ~50x, possibly with no accuracy loss. This changes the main result: the teacher moves from "useless at co-located speeds" towards the ~100 µs regime, where it is competitive at I ≥ 100 µs and becomes a viable slow arm for 4.1. Precedents: the audited STAC-ML LSTM results compute only the last step on the timed path; Fast WaveNet and Streaming KWS provide the cached conv mechanics.

**Design.**
1. **Exact streaming (no retrain).**
   - Implement a stateful wrapper that keeps a ring buffer of per-step conv/inception outputs.
   - When a new row arrives: compute the conv columns whose receptive field includes it (the last ~14 positions; derive the exact count from the padding: each k=4 "same" conv pads 2 on the right, the k=5 inception pads 2), then run the LSTM over those positions starting from a cached hidden state at position 100-14.
   - That cached state is produced off the critical path by running the LSTM over positions 1-86 of the *next* window after each update.
   - **Check:** max |logit difference| vs the full model on 10k validation rows (should be ~1e-5).
   - **Measure:** critical-path p50/p99 in TorchScript, one thread, M1 Max, plus idle-path cost. From event timestamps, compute the fraction of rows where the gap to the next update is shorter than the idle-path cost. On those rows, fall back to the full recompute (or the student) and charge that latency in the simulator.
2. **Causal retrain.**
   - Change every time conv to left-only padding.
   - Option A: keep the LSTM and run it as an RNN over the window.
   - Option B: replace the LSTM with a minGRU (2410.01201), whose 1-step update has no hidden-to-gate matmul.
   - Train with the same recipe, data split and seed count as the current DeepLOB, early stopping on validation loss.
   - Inference: 1 conv column per layer + 1 recurrent step per update.
   - **Compare:** validation then test accuracy, AUC and log-loss vs the original DeepLOB (a drop of more than ~0.2 points would be a meaningful cost). Also batch-1 latency, and simulator ticks at I = 10 µs, 100 µs, 1 ms.
3. **Hyper-parameters:**
   - The exact version has none.
   - Causal variant: choose only the epoch (by val loss) and, for minGRU, the hidden size from {32, 64}, on the validation day.
   - Test once.
4. **Effort:** exact version ~1 day; causal retrain ~1 day plus a training run.
5. **Deliverable:** a new DeepLOB row in the simulator table, and DeepLOB-streaming as the slow arm of the cascade in 4.1.

**Lower-priority but cheap, do alongside:** compile LightGBM with lleaves (1-2 h), and time the students in ONNX Runtime (2 h). Both change the latency column that every other comparison depends on.

## 5. Sources (all checked 2026-12-04)

NAS: [1807.11626](https://arxiv.org/abs/1807.11626), [1812.03443](https://arxiv.org/abs/1812.03443), [1812.00332](https://arxiv.org/abs/1812.00332), [1908.09791](https://arxiv.org/abs/1908.09791), [2007.10319](https://arxiv.org/abs/2007.10319), [2103.10584](https://arxiv.org/abs/2103.10584), [2106.08630](https://arxiv.org/abs/2106.08630), [2204.07615](https://arxiv.org/abs/2204.07615), [2101.08134](https://arxiv.org/abs/2101.08134), [2006.04647](https://arxiv.org/abs/2006.04647), [2102.01063](https://arxiv.org/abs/2102.01063), [2301.11300](https://arxiv.org/abs/2301.11300), [2210.03230](https://arxiv.org/abs/2210.03230), [2307.01998](https://arxiv.org/abs/2307.01998), [2408.08776](https://arxiv.org/abs/2408.08776); nn-Meter: [Microsoft Research](https://www.microsoft.com/en-us/research/?p=748264), DOI 10.1145/3458864.3467882.

Cascades / early exit: [2012.01988](https://arxiv.org/abs/2012.01988), [2307.02764](https://arxiv.org/abs/2307.02764), [1711.06664](https://arxiv.org/abs/1711.06664), [1901.09192](https://arxiv.org/abs/1901.09192), [1709.01686](https://arxiv.org/abs/1709.01686), [1810.07052](https://arxiv.org/abs/1810.07052), [1703.09844](https://arxiv.org/abs/1703.09844), [1708.06832](https://arxiv.org/abs/1708.06832), [2402.04513](https://arxiv.org/abs/2402.04513), [2305.05176](https://arxiv.org/abs/2305.05176), [2207.07061](https://arxiv.org/abs/2207.07061), [2506.08026](https://arxiv.org/abs/2506.08026).

Streaming / SSM: [1611.09482](https://arxiv.org/abs/1611.09482), [2005.06720](https://arxiv.org/abs/2005.06720), [2111.00396](https://arxiv.org/abs/2111.00396), [2208.04933](https://arxiv.org/abs/2208.04933), [2303.06349](https://arxiv.org/abs/2303.06349), [2312.00752](https://arxiv.org/abs/2312.00752), [2410.01201](https://arxiv.org/abs/2410.01201); NVIDIA STAC-ML blog: <https://developer.nvidia.com/blog/achieving-single-digit-microsecond-latency-inference-for-capital-markets/>.

Tiny architectures / runtimes: [2404.19756](https://arxiv.org/abs/2404.19756), [2407.16674](https://arxiv.org/abs/2407.16674), [2203.05556](https://arxiv.org/abs/2203.05556), [2410.24210](https://arxiv.org/abs/2410.24210), [2106.11959](https://arxiv.org/abs/2106.11959), [1909.06312](https://arxiv.org/abs/1909.06312), [1711.09784](https://arxiv.org/abs/1711.09784), [2010.04804](https://arxiv.org/abs/2010.04804), [2302.03213](https://arxiv.org/abs/2302.03213), [1802.04799](https://arxiv.org/abs/1802.04799), [2106.03037](https://arxiv.org/abs/2106.03037), [2506.12665](https://arxiv.org/abs/2506.12665), [2302.06117](https://arxiv.org/abs/2302.06117); lleaves: <https://github.com/siboehm/lleaves>.

Finance / LOB: FastBiNLOB [2606.25986](https://arxiv.org/abs/2606.25986) (fetched; Table 4 latencies); MBOFormer [2610.02917](https://arxiv.org/abs/2610.02917) (fetched); LOBIN [2608.02424](https://arxiv.org/abs/2608.02424) (fetched); TIP-Search [2506.08026](https://arxiv.org/abs/2506.08026) (abstract only); TLOB [2502.15757](https://arxiv.org/abs/2502.15757); LOBCAST [2308.01915](https://arxiv.org/abs/2308.01915); Briola et al. [2007.07319](https://arxiv.org/abs/2007.07319), [2403.09267](https://arxiv.org/abs/2403.09267); Fu et al. [2511.07110](https://arxiv.org/abs/2511.07110) (LLM-feature distillation into multiple students with a Hajek-MoE; no latency-aware routing); T-KAN [2601.02310](https://arxiv.org/abs/2601.02310); TABL [1712.00975](https://arxiv.org/abs/1712.00975); BiN [2003.00598](https://arxiv.org/abs/2003.00598); DeepLOB [1808.03668](https://arxiv.org/abs/1808.03668); LOBERT [2511.12563](https://arxiv.org/abs/2511.12563) (states latency was not a priority). STAC-ML figures are taken from the NVIDIA blog (vendor-reported, audited by STAC per the blog); STAC pages themselves were not opened.

**Not verified / caveats:** the ONNX Runtime per-call overhead for our nets; tinygrad performance; the streaming DeepLOB latency estimates (0.25-0.35 ms exact, 20-50 µs causal), which are my arithmetic from the measured 1.76 ms and must be measured; lleaves numbers are the author's own benchmark on a different CPU.
