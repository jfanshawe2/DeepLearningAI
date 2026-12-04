# H1: Pruning, quantisation and weight-importance methods for our tiny LOB models

*Survey written 2026-12-04. Read alongside `C_distillation_and_compression_methods.md` (which already lists Deep Compression, LTH and PTQ/QAT in one line each) and `B_low_latency_inference_cpp_fpga_cache.md` (hls4ml, cache fit, int8 VNNI). This file goes deeper on pruning, quantisation and weight importance, and does not repeat those files.*

**Verification:** every arXiv ID below was checked against the arXiv API on 2026-12-04, and its title and first authors matched. Other links were fetched. Anything I could not confirm is marked **[unverified]**. Latency estimates for our own models are my reasoning, not measurements, and are labelled as estimates.

---

## 0. The bottom line

1. **Our latencies come from the framework, not the arithmetic.** The 4.6k MLP does about 5k multiply-adds, and the tiny conv about 8-20k. On one core that is well under 1 µs of compute, yet TorchScript takes 10.5-22 µs (see `results/distill_results.md`, caveat 5). So removing weights, in any way, cuts almost no wall-clock time while the model runs in PyTorch. Pruning or quantisation only pays off in latency **after** the model is ported to hand-written C (or an FPGA). In C, latency grows roughly with the number of dense multiply-adds.
2. **Unstructured sparsity will not speed up our students on a CPU.** Masked dense weights take exactly the same time. Sparse kernels have per-nonzero indexing overhead, and the published CPU and mobile speedups need large layers and 70-90%+ sparsity (Elsen et al. 2019). One 2026 CPU study measured 50% unstructured pruning as *slightly slower* (Zhou & Shen 2026). Only **structured** pruning (removing whole neurons or channels) shrinks the dense matrix and so the latency. NVIDIA's 2:4 semi-structured sparsity is a GPU tensor-core feature (Mishra et al. 2021) and does nothing on our CPU.
3. **For DeepLOB (1.8 ms), structured channel pruning and int8 could plausibly give a 2-4x speedup** (estimate). That still leaves it about 100x slower than the students, so it does not change the latency ranking.
4. **The interesting result from pruning here is scientific, not a speedup.** Questions worth answering: do our 4.6k-17k students hide winning tickets, i.e. are they over-parameterised even at this size? Which inputs (book levels, features, lags) survive pruning? Does a structurally pruned network beat a narrow dense network trained from scratch at the same latency?
5. **We found no peer-reviewed paper that prunes or quantises a limit-order-book model.** Recent compact-LOB papers (FastBiNLOB 2026, MBOFormer 2026) get their small size from architecture design and time FP32 PyTorch. So applying lottery tickets and int8 to LOB students is a genuine, if small, gap.

---

## 1. Candidate methods

Effects are estimated for our models: the 4.6k feature MLP, the 17k raw MLP, the 8.4k tiny conv, and the 61.6k DeepLOB. They are judged at batch 1 on one CPU core, against a baseline of about 0.657-0.665 accuracy where differences between models are tenths of a point. "PyTorch latency" means TorchScript as used now. "C latency" means a hand-written kernel (plan item, section 7).

| Method | Key paper(s), year | Maturity | What it does (one line) | Expected effect on our tiny CPU models | PyTorch effort | Finance/HFT precedent |
|---|---|---|---|---|---|---|
| Magnitude pruning plus fine-tuning | Han et al., [1506.02626](https://arxiv.org/abs/1506.02626) (2015); Deep Compression [1510.00149](https://arxiv.org/abs/1510.00149) (2015); gradual schedule, Zhu & Gupta [1710.01878](https://arxiv.org/abs/1710.01878) (2017) | Classic | Zero the smallest-magnitude weights, retrain the rest, repeat | Accuracy: probably within 0.1 pt down to 30-50% density (estimate; tiny nets have less slack than ImageNet nets). Latency: **0** in PyTorch (masked dense), about 0 in C unless rows or columns are removed. Main gain is model size, which already fits L1 | 2-4 h (`torch.nn.utils.prune`) | No |
| Iterative magnitude pruning with rewinding (lottery tickets) | Frankle & Carbin [1803.03635](https://arxiv.org/abs/1803.03635) (2019); late rewinding, "Stabilizing the LTH" [1903.01611](https://arxiv.org/abs/1903.01611) (2019); linear mode connectivity [1912.05671](https://arxiv.org/abs/1912.05671) (2020); LR rewinding vs fine-tuning, Renda et al. [2003.02389](https://arxiv.org/abs/2003.02389) (2020); survey [2403.04861](https://arxiv.org/abs/2403.04861) (2024) | Established | Train, prune 20%, reset the survivors to early-training weights, retrain; repeat | Accuracy: the original paper finds MLP tickets matching dense accuracy at about 10-20% density on MNIST. Ours may match at 20-50% (estimate). Latency: as above (0 unstructured; proportional to width if neuron-structured, in C only). Scientific value: high (section 2) | 6-10 h for students; DeepLOB costs 5-10 full retrains per seed | No (searched; none found) |
| Early-bird tickets | You et al. [1909.11957](https://arxiv.org/abs/1909.11957) (2020) | Established | Masks settle early in training; detect via mask distance and skip full training rounds | Same masks as IMP at a fraction of the cost. Useful only to make IMP on DeepLOB affordable | +2 h on top of IMP | No |
| Pruning at initialisation (SNIP, GraSP, SynFlow) | SNIP [1810.02340](https://arxiv.org/abs/1810.02340) (2018); GraSP [2002.07376](https://arxiv.org/abs/2002.07376) (2020); SynFlow [2006.05467](https://arxiv.org/abs/2006.05467) (2020); critique [2009.08576](https://arxiv.org/abs/2009.08576) (2020); random tickets [2009.11094](https://arxiv.org/abs/2009.11094) (2020) | Established | Score weights before training (gradient sensitivity, gradient flow, data-free synaptic flow), prune once, train once | Cheaper than IMP but generally worse. Frankle et al. 2020 show these methods are robust to randomly shuffling the mask within a layer, so what they really choose is per-layer sparsity. Expect no better than random masks with tuned per-layer density. Latency: 0 | 2-3 h each | No |
| Movement pruning | Sanh et al. [2005.07683](https://arxiv.org/abs/2005.07683) (2020) | Established | Prune weights that move towards zero during fine-tuning (first-order score) | Designed for fine-tuning a pre-trained model (BERT). We train from scratch, so magnitude is the natural criterion. Low priority | 3-4 h | No |
| Structured (neuron/channel) pruning | Wen et al. [1608.03665](https://arxiv.org/abs/1608.03665) (2016); Taylor importance, Molchanov et al. [1611.06440](https://arxiv.org/abs/1611.06440), [1906.10771](https://arxiv.org/abs/1906.10771); DepGraph / Torch-Pruning [2301.12900](https://arxiv.org/abs/2301.12900) (2023); "Rethinking the value of pruning" [1810.05270](https://arxiv.org/abs/1810.05270) (2018) | Established | Remove whole hidden units or conv channels so the network becomes a smaller dense network | **The only pruning that cuts latency.** C latency falls about in proportion to MACs (estimate: 64-32 to 32-16 halves about 0.3 µs). PyTorch gain under 1 µs, because overhead dominates. Liu et al. 2018 show a pruned architecture trained from scratch often matches the pruned-and-fine-tuned one, so the control must be "narrow dense from scratch". DeepLOB: channel pruning of conv/inception blocks and LSTM hidden size could give a 2-4x speedup (estimate) | 4-8 h (manual for MLP; Torch-Pruning for DeepLOB) | No |
| Second-order / OBS family | OBD, LeCun et al. [NeurIPS 1989](https://proceedings.neurips.cc/paper/1989/hash/6c9882bbac1c7093bd25041881277658-Abstract.html); OBS, Hassibi & Stork [NeurIPS 1992](https://proceedings.neurips.cc/paper/1992/hash/303ed4c69846ab36c2904d3ba8573050-Abstract.html); WoodFisher [2004.14340](https://arxiv.org/abs/2004.14340) (2020); SparseGPT [2301.00774](https://arxiv.org/abs/2301.00774) (2023) | Classic to established | Use (approximate) Hessian curvature to pick weights whose removal raises loss least, and update the remaining weights to compensate | Our nets are so small that the exact Hessian is tractable (4.6k² is about 21M entries, fine; 17k² is about 290M floats, borderline). So true OBS is possible, a cute point. Gain over IMP with retraining is expected to be small, since retraining is cheap for us. SparseGPT exists for when you *cannot* retrain | 6-10 h (exact OBS for the 4.6k MLP) | No |
| Wanda (activation-aware importance) | Sun, Liu, Bair, Kolter [2306.11695](https://arxiv.org/abs/2306.11695) (2023) | Recent-established | Score = \|W_ij\| x \|\|X_j\|\|₂ (weight times input-activation norm), pruned per output row, no retraining | A cheap criterion that is better motivated than raw magnitude when input scales differ, which they do for our features vs z-scored raw sizes. Worth trying as the **importance criterion inside IMP** and to rank whole input features. Latency: same as the pruning type used | 1-2 h on top of IMP | No |
| Super weights / massive activations probe | Yu et al., "The Super Weight in LLMs" [2411.07191](https://arxiv.org/abs/2411.07191) (2024); Sun et al., "Massive Activations" [2402.17762](https://arxiv.org/abs/2402.17762) (2024) | Recent | Find the 1-6 scalar weights whose removal destroys the model (located via activation spikes at `down_proj`) | Not a compression method; a diagnostic. For our students: zero the top-k weights by \|w\| x activation and see whether one weight or a few carry the model. Tiny nets trained without huge LRs on billions of tokens probably lack such outliers (estimate), which is itself a reportable finding | 1-2 h | No |
| Post-training int8 (static, per-channel) | Jacob et al. [1712.05877](https://arxiv.org/abs/1712.05877) (2017); Krishnamoorthi [1806.08342](https://arxiv.org/abs/1806.08342) (2018); Nagel et al. white paper [2106.08295](https://arxiv.org/abs/2106.08295) (2021) | Classic | Calibrate scales on a few thousand validation rows, store int8 weights and activations, accumulate in int32 | Accuracy: usually 0-0.1 pt loss for small MLPs/convs with per-channel weight scales (estimate; must check, since our margins are 0.1-0.3 pt). Latency in PyTorch: probably none or negative at this size, because quantise/dequantise ops add overhead (`quantize_dynamic` re-quantises activations every call) [estimate, unverified]. In C: int8 SIMD dot products give maybe 2x over float C, i.e. tenths of a µs | 2-3 h (PyTorch eager/FX), 1-2 days for an int8 C kernel | Hobby repo only: [NSWQuant](https://github.com/SathyaMaragani/NSWQuant), a 532-byte integer-only int8 LOB model claiming about 0.14 µs/tick in C; hardware and accuracy not reported [claim unverified] |
| Quantisation-aware training (int8/int4) | Jacob et al. 2017 (above); LSQ etc. in Nagel 2021 | Established | Fake-quantise during training (straight-through estimator) so weights adapt to the grid | Recovers most PTQ loss at int4. Compatible with distillation: QAT *while* distilling is standard. Needed only if PTQ int8 loses more than about 0.05 pt | 3-5 h | Same as above |
| Mixed / learned per-weight precision (includes pruning as 0-bit) | QKeras/AutoQKeras, Coelho et al. [2006.10159](https://arxiv.org/abs/2006.10159) (2020); **HGQ**, Sun et al. [2405.00645](https://arxiv.org/abs/2405.00645) (2024); [HGQ2 docs](https://calad0i.github.io/HGQ2/) | Recent (2024-25) | Learn a bit-width for every weight and activation by gradient descent; weights driven to 0 bits are pruned | Built for exactly our regime: tiny MLPs with sub-µs latency (CERN L1 triggers). Gives a single accuracy-vs-bit-ops curve that combines pruning and quantisation and maps directly to fixed-point C or hls4ml. CPU gain only once in C. Main value is the FPGA story and a principled "how few bits does the edge need" result | 1-2 days (Keras 3; HGQ2 lists a PyTorch backend but warns that conv layers are less numerically stable on torch, per its [status page](https://calad0i.github.io/HGQ2/status.html)) | No (physics only) |
| Fixed point for FPGA (hls4ml) | Duarte et al. [1804.06913](https://arxiv.org/abs/1804.06913) (2018) | Established | `ap_fixed<W,I>` weights, fully unrolled, about 100 ns MLPs | Already covered in file B. For us: the FPGA latency column in the simulator (about 0.1-1 µs) | 1-3 days to synthesise; stretch | STAC-ML LSTMs on FPGA (file B); no LOB paper |
| LLM weight-only quantisation (GPTQ, AWQ, SmoothQuant) | GPTQ [2210.17323](https://arxiv.org/abs/2210.17323) (2022); AWQ [2306.00978](https://arxiv.org/abs/2306.00978) (2023, MIT Han lab); SmoothQuant [2211.10438](https://arxiv.org/abs/2211.10438) (2022, MIT Han lab) | Recent-established | Second-order rounding (GPTQ); protect the about 1% salient channels found via *activation* magnitude (AWQ); move activation outliers into weights (SmoothQuant) | Built for memory-bound 7B+ models at int4/int3. Our models are compute- and overhead-bound and int8 is enough. The transferable idea is **use activation statistics, not weight magnitude, to judge importance** (same as Wanda) | n/a (ideas only) | No |
| Binary / ternary networks | BNN, Courbariaux et al. [1602.02830](https://arxiv.org/abs/1602.02830) (2016); XNOR-Net [1603.05279](https://arxiv.org/abs/1603.05279) (2016); TWN [1605.04711](https://arxiv.org/abs/1605.04711) (2016); BitNet b1.58 [2402.17764](https://arxiv.org/abs/2402.17764) (2024) | Classic (plus a 2024 LLM revival) | Weights (and maybe activations) in {-1,+1} or {-1,0,+1}; multiplies become XNOR-popcount or add/sub | Accuracy loss for tiny nets is typically large (points, not tenths), which our 0.1-0.3 pt margins cannot absorb (estimate). CPU speedup needs bit-packed C. Natural fit for FPGA LUTs (FINN), not our CPU. Low priority; maybe ternary first layer as a curiosity | 4-6 h | No |

**Evidence on question 1 (does unstructured sparsity reduce batch-1 CPU latency for tiny dense nets?).**
- **Elsen, Dukhan, Gale, Simonyan, "Fast Sparse ConvNets"** ([1911.09723](https://arxiv.org/abs/1911.09723)) explicitly calls the belief that sparse FLOP savings do not turn into real speedups "conventional wisdom". They then show that, with dedicated XNNPACK sparse kernels, sparse MobileNets get 1.3-2.4x on a Snapdragon 835. That required large 1x1 conv layers, high sparsity and hand-written kernels. Nothing comparable exists for a 64x32 linear layer, where the matrix (2k weights) already sits in L1 and index decoding would dominate.
- **Hoefler et al. survey** ([2102.00554](https://arxiv.org/abs/2102.00554)) covers "mechanisms to exploit sparsity in practice". It is the standard reference for the point that unstructured sparsity needs high sparsity plus specialised kernels or hardware to be faster.
- **Zhou & Shen 2026, "Prune-Quantize-Distill"** ([2604.04988](https://arxiv.org/abs/2604.04988)): "unstructured sparsity can reduce model storage while failing to accelerate (and sometimes slightly slowing down) standard CPU execution"; int8 QAT gave the main CPU speedup. This is CIFAR ResNets, not tiny nets, so it is even more favourable to sparsity than our case.
- **Mishra et al. 2021** ([2104.08378](https://arxiv.org/abs/2104.08378)): 2:4 structured sparsity is accelerated by Ampere sparse tensor cores, which is GPU-only.
- **Hedges 2026 (FastBiNLOB)** ([2606.25986](https://arxiv.org/abs/2606.25986)): on LOB models, counted work predicts measured CPU latency poorly (R² 0.89 for structural work vs 0.47 for latency; a CatBoost model with 23x more counted work ran 15x faster than an HGB). This is direct LOB evidence that parameter or FLOP counts are the wrong target and wall-clock time must be measured.
- **Our own data:** the three students differ 4x in parameters but only 2x in latency, and all are dominated by about 10 µs of TorchScript dispatch.
- **Conclusion:** unstructured pruning means zero latency gain for our students, in PyTorch or in C. Neuron/channel pruning gives a gain proportional to MACs, but only once we are in C. In PyTorch the gain is under 1 µs, about 0.05 of a 10 µs step.

---

## 2. Lottery-ticket / iterative-importance pruning: recommended protocol

The goal is to test whether our distilled students (and DeepLOB) contain sparse or narrower subnetworks that train to the same accuracy, and whether the structured version buys latency.

**Models, in order:** 4.6k feature MLP, then the 8.4k tiny conv (best accuracy), then the 17k raw MLP. DeepLOB last and only if time allows: each round is a full retrain, so use early-bird masks or 3 rounds of 40% pruning.

**Training inside every round:** exactly the current recipe: the same days, the same alpha = 0.5 soft-label distillation with the same teacher (LightGBM for the feature MLP, Average for the raw students), early stopping on validation loss. Pruning must not change the loss; otherwise distillation and pruning effects get mixed up.

**Importance criterion:**
- Primary: **global magnitude** across hidden layers (Frankle & Carbin), as the standard LTH baseline.
- Ablation: **Wanda-style \|w\| x \|\|x\|\|₂**, with input norms from about 10k training rows. Our input scales are heterogeneous (34 engineered features vs z-scored raw sizes vs tick-distance prices), so magnitude alone is biased.
- Structured variant: score each hidden neuron or conv channel by the L2 norm of its outgoing weights times its mean \|activation\|, or by first-order Taylor importance (Molchanov 2019). Prune whole units.
- Keep at full density: the symbol embedding and the 2-unit output layer (or prune the output at half the rate, as Frankle & Carbin did for output layers).

**Prune rate per round:** 20% of remaining weights per round for unstructured (the paper's rate for fully connected layers). For structured, 12.5% of units per round (64 to 56 to 49 and so on), because each unit removed is a large step in a tiny network.

**Rewinding point:**
- Rewind surviving weights to their values after about 1-2 epochs (about 2-5% of training), i.e. late rewinding (Frankle et al. 2019/2020). Rewinding to step 0 works for small MNIST MLPs, but stability analysis (linear mode connectivity) shows that larger or harder settings need a later rewind point.
- Report three arms: (a) rewind to init, (b) rewind to epoch k, (c) learning-rate rewinding / fine-tune only (Renda et al. 2020).
- First, do the cheap stability check from 1912.05671: train two copies from the epoch-k checkpoint with different data order, then measure the error barrier on the straight line between them. If there is no barrier, epoch k is a good rewind point.

**Number of rounds:** 10-15 unstructured rounds (0.8^10 is about 11% density, 0.8^15 is about 3.5%). Stop early once validation accuracy falls more than about 0.3 pt below dense. Structured: about 6-8 rounds (down to roughly 25-35% of units). For the 4.6k MLP each round takes minutes, so 15 rounds x 3 seeds x 3 arms is affordable.

**Controls (essential, or the result means nothing):**
1. **Random reinitialisation** of the winning mask: tests whether the init matters, which is the actual LTH claim.
2. **Random mask** with the same per-layer density: Su et al. 2020 and Frankle et al. 2020 show this is often what really matters.
3. **Narrow dense network trained from scratch** with the same number of nonzeros (unstructured) or the same width (structured), with the same distillation. This is the Liu et al. 2018 control and the only fair latency comparison.
4. The dense distilled baseline from `distill_results.md`.

**Avoiding overfitting and selection bias:**
- **Pick the sparsity level on the validation day only.** Rule: the sparsest level whose mean validation loss across seeds is within one standard error of dense (or within 0.1 pt validation accuracy). Fix this rule *before* looking at results, and evaluate the test day once for that level only.
- Also show the full test-accuracy-vs-density curve in an appendix, clearly labelled as not used for selection.
- **Seeds:** use at least 3 (5 preferred, since effects are a few tenths of a point). Each seed finds its own mask. Report mean and [min, max] as in the existing tables. Report mask overlap (Jaccard) across seeds: low overlap means "a ticket" is not a stable object here.
- Every round's early stopping uses the validation day. This is a mild repeated use of validation, so do not also tune the prune rate or rewind point on validation for each model separately. Fix them from the 4.6k MLP and reuse them.
- Non-stationarity check: train the mask on the train days, then report whether it holds on the later test day relative to dense. Optional: does a ticket found on QQQ transfer to NVDA?

**Latency measurement:** for structured tickets only, export the resulting narrow dense net and time it (a) in TorchScript and (b) in the C kernel, batch 1, one pinned core, p50/p99. Then feed both into the simulator. For unstructured tickets, report nonzeros and bytes only, and say explicitly that latency is unchanged.

**Results that would be interesting:**
- **Strong:** a structured ticket (e.g. 64-32 down to 24-12) that keeps the dense distilled accuracy within seed noise **and beats the same-width dense net trained from scratch**. That contradicts Liu et al. for this regime and gives a C-latency gain, which then has to be checked in the simulator.
- **Interpretable:** pruning the *first layer* of the raw students or DeepLOB acts as learned feature selection. Which of the 34 features, which book levels (1 vs 5) and which lags (of the last 10 updates) survive at 10% density? That can be compared with LightGBM feature importance.
- **Negative but publishable:** "even 4.6k-parameter LOB students are not over-parameterised: accuracy drops at 50% density and winning tickets do no better than random masks". This contrasts usefully with the LTH image results and says something about the low signal-to-noise ratio of LOB data.
- **DeepLOB:** a channel-pruned DeepLOB at 25-50% of channels with no validation loss. That shows the teacher is mostly redundant capacity, consistent with the 8.4k tiny conv matching it.

---

## 3. Identifying the "MIT ... Qwen" work

**Most likely: "Sparks of Weight-Space Programming: LLMs can natively read & write neural network weights"**, by Rikiya Takehi, Jayden Teoh, Alex Zhang and Omar Khattab, MIT CSAIL. It is a blog post dated 2 Nov 2026 and is not peer-reviewed: <https://rikiyat.github.io/blog/weight-space-programming/> (fetched).

- **What it did:** a frontier model, reported as "GPT-6 Astra", read the weights of **Qwen3.5-0.8B** and found one direction written by the MLPs of layers 15 and 19 that drives reasoning loops. It subtracted that direction from 64 output columns per layer: **131,072 weights, 0.016% of the model**.
- **Effect:** MATH-500 rose from 7.9% to 48.1%, GSM8K from 13.8% to 67.1%, IFEval from 21.0% to 62.3%. The share of answers hitting the token limit fell from 93% to 33%.
- **What the authors themselves say:** the edit removed an *obstacle* (a looping behaviour), it "could not add an ability the model lacked", the same approach failed on Gemma 3 270M, and the edit used forward passes on GSM8K/MATH training problems.
- **Follow-ups:** several 2026 arXiv replications exist. For example, [2611.09382](https://arxiv.org/abs/2611.09382) found path-dependent gains: three independent math searches gave +29.5, +5.0 and +27.3 points, and some development gains did not hold out of sample.
- **Coverage:** press coverage (e.g. [36kr](https://eu.36kr.com/en/p/4053239918728070), [mayhemcode](https://www.mayhemcode.com/2026/11/mit-weight-space-programming-explained.html)) frames it as "a tiny set of weights controls the capability", which is likely the version the student heard.

**Related work the student may be mixing in:**
- **"The Super Weight in Large Language Models"** (Yu, Wang, Shan, Reed, Wan; **Apple and Notre Dame, not MIT**; [2411.07191](https://arxiv.org/abs/2411.07191), 2024). This is the "removing one weight breaks the model" result. Zeroing **one scalar** in an early `mlp.down_proj` drops Llama-7B average zero-shot accuracy from 70.1 to 35.1 and raises WikiText perplexity from 5.7 to 1211. Removing the 7,000 next-largest outliers barely matters. Their index covers Llama, Mistral, OLMo and Phi-3, **not Qwen**.
- **AWQ** ([2306.00978](https://arxiv.org/abs/2306.00978)) and **SmoothQuant** ([2211.10438](https://arxiv.org/abs/2211.10438)), MIT Han lab. AWQ: "protecting only 1% salient weights can greatly reduce quantization error", where salience comes from activations, not weights. This is the canonical *MIT* salient-weights paper, but it is about Llama/OPT-era models rather than Qwen specifically.
- **"Massive Activations in LLMs"** ([2402.17762](https://arxiv.org/abs/2402.17762), 2024): a few huge activations act as fixed biases. This is the activation-side partner of super weights.
- **"RL finetunes small subnetworks in LLMs"** ([2505.11711](https://arxiv.org/abs/2505.11711), 2025; Mukherjee et al., not MIT): RL updates only a sparse subset of parameters. It is sometimes cited in the same "few weights matter" conversation.
- **Affiliation note:** I checked author lists, not affiliations, for these. AWQ's affiliation is inferred from its `mit-han-lab` code repository. **[affiliations other than the blog post and the Super Weight paper are unverified]**

**What carries over to tiny networks:**
1. **Measure importance with activations, not just weight magnitude.** Super Weight, AWQ, SmoothQuant and Wanda all agree on this. It argues for the Wanda criterion in section 2.
2. **Outliers matter for quantisation:** keep any outlier weight in higher precision, or use per-channel scales. Our nets may have none, which is a 1-hour check (section 1, "super weights probe").
3. **The weight-space-programming result is about editing behaviour in a 0.8B model with billions of redundant weights.** It says nothing direct about 5k-parameter nets, where we expect capacity to be spread out. Report it as motivation for the probe, not as a method to copy.

---

## 4. Finance / LOB / HFT precedent (honest assessment)

Precedent is sparse. Searches for pruning, lottery tickets or quantisation combined with limit order books, HFT or financial time series returned **no peer-reviewed paper** that applies these methods to an LOB model. What exists:
- **Hedges 2026, "The Inference-Compute Frontier for Limit Order Book Prediction"** ([2606.25986](https://arxiv.org/abs/2606.25986)), which introduces FastBiNLOB. It is about compute-efficient *architecture*, timed as eager FP32 PyTorch at batch 1 on an Apple M3 Max with 12 threads. FastBiNLOB H96 has 366k parameters and runs at 1.60 ms, vs 2.10 ms for an MLPLOB reference. **It uses no pruning, quantisation or distillation**; its useful contribution for us is the warning that counted work does not predict latency.
- **Schaurecker et al. 2026, "Event History Over Scale"** ([2610.02917](https://arxiv.org/abs/2610.02917)): MBOFormer, 7.2k parameters, 0.48 ms median, single M2 thread, FP32. Their table times DeepLOB (143.9k parameters in their version) at 3.47 ms, which is useful for our DeepLOB comparison. Again, small size comes from design; **no compression is applied.**
- **NSWQuant** (GitHub hobby project, [link](https://github.com/SathyaMaragani/NSWQuant)): an integer-only int8 LOB mid-price model in C, 532 bytes, claiming about 0.14 µs per tick, tested on FI-2010 and crypto. It has no paper, no stated hardware and no float-vs-int8 accuracy figures **[claims unverified]**. It is the only int8 LOB precedent I found.
- **FPGA finance:** STAC-ML LSTM benchmarks and an FPGA XGBoost thesis (see file B). These are quantised by necessity but publish no accuracy-vs-precision study.
- **Lottery tickets in finance:** none found. The 2024 LTH survey ([2403.04861](https://arxiv.org/abs/2403.04861)) covers vision, NLP, GNNs and generative models, not time series or finance.

So an LTH plus int8 study on distilled LOB students, with latency charged in a simulator, would be new as far as we can find.

---

## 5. Recommendation: the two methods to test in a few days

**1. Well-known: iterative magnitude pruning with late rewinding (lottery tickets), in an unstructured arm and a neuron-structured arm, with the narrow-dense-from-scratch control.**
- It is what the student wants to implement, and the protocol in section 2 is a few hundred lines on top of `distill.py`.
- The 4.6k MLP retrains in minutes, so 3-5 seeds x 10-15 rounds x 3 arms fits in a day of compute.
- It yields a clean scientific result either way: tickets exist or they do not, they beat random masks or they do not, structured beats narrow-dense or it does not.
- It also gives the only pruning variant with a real latency payoff (structured, once in C).
- Add the **Wanda criterion** as a 1-hour ablation of the importance score. That connects the project to the "salient weights" story behind the MIT/Qwen and Super Weight results.
- Expected outcome (estimate): unstructured tickets hold to about 20-40% density; structured ones roughly match narrow-dense. That is honest and useful.

**2. Recent: learned per-weight mixed precision with pruning as 0-bit, i.e. HGQ (Sun et al. 2024, [2405.00645](https://arxiv.org/abs/2405.00645)). Fallback: plain int8 QAT plus an int8 C kernel.**
- HGQ was built for exactly our size and latency class: tiny MLPs and convs that must run in under 1 µs in CERN triggers.
- It optimises bit-widths by gradient descent jointly with accuracy, so one run gives a combined pruning-and-quantisation Pareto curve (accuracy vs effective bit-operations).
- The resulting fixed-point model maps straight to hand-written C or hls4ml, linking the project's C and FPGA latency columns.
- It is recent (2024-25), has no finance precedent, and answers a question the simulator makes concrete: how few bits does the edge need before we lose a tenth of a point?
- **Risk:** it is Keras 3, and its torch backend is flagged as less stable for conv layers. If porting takes more than a day, do int8 QAT in PyTorch (per-channel weights, distillation kept on), check accuracy loss on validation, and time it in the int8 C kernel. In PyTorch itself, expect no speedup at our size.
- **Report honestly:** quantisation's CPU gain here is at most tenths of a µs per inference in C. Its value is the FPGA and L1-fit story and showing the accuracy cost is under 0.05 pt.

**Deprioritised:** pruning-at-init methods (dominated by IMP and random-mask controls), movement pruning (made for fine-tuning pre-trained models), and binary/ternary nets (accuracy cost far above our 0.1-0.3 pt margins). Exact OBS on the 4.6k MLP is a nice optional extra.

---

## Sources (all fetched or confirmed via the arXiv API on 2026-12-04)

- Pruning: 1506.02626, 1510.00149, 1710.01878, 1803.03635, 1903.01611, 1912.05671, 2003.02389, 1909.11957, 1810.02340, 2002.07376, 2006.05467, 2009.08576, 2009.11094, 2005.07683, 1608.03665, 1611.06440, 1906.10771, 2301.12900, 1810.05270, 2004.14340, 2301.00774, 2306.11695, 2003.03033, 2102.00554, 1911.09723, 2104.08378, 2604.04988, 2403.04861. OBD and OBS: NeurIPS proceedings links above.
- Weight importance in LLMs: 2411.07191, 2402.17762, 2306.00978, 2211.10438, 2505.11711; MIT CSAIL blog <https://rikiyat.github.io/blog/weight-space-programming/>; replication 2611.09382.
- Quantisation: 1712.05877, 1806.08342, 2106.08295, 2210.17323, 2006.10159, 2405.00645 (HGQ2 docs <https://calad0i.github.io/HGQ2/>), 1804.06913, 1602.02830, 1603.05279, 1605.04711, 2402.17764.
- LOB: 2606.25986, 2610.02917, <https://github.com/SathyaMaragani/NSWQuant>.
- All arXiv links are of the form `https://arxiv.org/abs/<id>`.
