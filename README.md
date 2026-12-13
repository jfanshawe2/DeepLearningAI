# Fast Enough to Matter: Distilling Order-Book Models for Low-Latency Market Making

STAT UN3108: Applied Deep Learning and AI, Columbia University, Fall 2026

**Group member:** Jack Fanshawe (sole member)

## 1. Introduction

This repository reproduces DeepLOB and asks whether its predictive edge survives the latency constraints of market making.

- **Setting:** a software market maker on a CPU server near the exchange: no FPGA, and no GPU on the decision path (one-at-a-time GPU inference is measurably slower than CPU). It predicts the direction of the next mid-price change on Nasdaq and pulls the quote that is about to be run over.
- **The tension:** on our Nasdaq data the next mid change arrives a median 2-26 ms after a book update (QQQ, NVDA). DeepLOB takes ~2 ms per prediction on one CPU thread (the paper's 0.253 ms is a batched GPU figure); a 4.6k-parameter MLP student takes ~0.01 ms.
- **The question:** how much of each model's edge is left once its own inference time is charged, and can a fast student distilled from a slow teacher keep it?
- **The answer depends on the competitive environment.** Speed only matters relative to whoever else is racing for the same price change, so results are reported as curves against total latency (own infrastructure + model), with and without a faster rival, rather than as one profit number. Readers place themselves on the curve (FPGA shop, co-located software, nearby data centre, retail).

- **Selected paper:** Z. Zhang, S. Zohren, S. Roberts, *DeepLOB: Deep Convolutional Neural Networks for Limit Order Books*, IEEE Transactions on Signal Processing, 2019 ([arXiv 1808.03668](https://arxiv.org/abs/1808.03668)).
- **Main contribution of the paper:** a CNN + inception + LSTM network that learns features directly from raw limit-order-book snapshots and predicts mid-price direction, beating hand-crafted-feature models on the FI-2010 benchmark and transferring to unseen LSE stocks.

## 2. Live Demo (optional)

Kalshi BTC live-trading replay (the demo shown in the presentation): open `demo/kalshi/index.html` in Chrome. No install needed; see `demo/README.md`.

## 3. Chosen Result

- **Result targeted for reproduction:** DeepLOB accuracy / precision / recall / F1 on FI-2010, Setup 2 (train days 1-7, test days 8-10), prediction horizons k = 10, 20, 50. Paper F1: 83.40 / 72.82 / 80.35 %.
- **Why it matters:** it is the paper's headline evidence that a deep model on raw book data beats feature-based models; our extension asks whether that advantage still holds on recent Nasdaq data, against strong tree baselines, and after latency is charged.
- **Reference in original paper:** Table II (Setup 2). Table I (Setup 1, anchored 9-fold, k = 10, 50, 100) is a possible second target; Table III reports DeepLOB's forward time (0.253 ms, GPU).

## 4. GitHub Contents

| Path | Contents |
|------|----------|
| `README.md` | This file |
| `code/` | Re-implementation code, configs, and scripts |
| `data/` | Datasets, or a README on how to obtain them |
| `results/` | Generated figures, tables, and logs |
| `poster/` | PDF of the slides presented in class (`DistillationLearning_HFT_slides.pdf`) and shared figures (`figures/`) |
| `slides/` | Deck builder (`build_deck.py`, `--public` for the repository version), figures (`make_figures.py`) and a previewer |
| `report/` | PDF of the final two-page report |
| `LICENSE` | MIT License |
| `.gitignore` | Files ignored by Git |
| `code/data/` | ITCH download, parser, order-book rebuild, features (`download_itch.py`, `itch_parse.py`, `book.py`, `features.py`, `select_symbols.py`) |
| `deeplob_reproduction/` | **DeepLOB reproduction on FI-2010** (paper Table II): model, training script, results, figure, own README |
| `code/models/` | Baselines (`baselines.py`), MLPs (`mlp.py`), learning curve (`learning_curve.py`), batch-1 latency (`latency.py`), DeepLOB on Nasdaq (`train_deeplob_itch.py`), saved test predictions (`save_predictions.py`), distillation (`distill.py`), raw-window students (`students.py`, `distill_raw.py`), seven distillation methods (`distill_methods.py`) |
| `code/sim/` | Latency-aware simulator (`latency_sim.py`), deadline-aware cascade (`cascade.py`), market-making PnL backtest (`pnl_backtest.py`) |
| `code/compress/` | Lottery-ticket pruning (`prune.py`), int8 PTQ/QAT (`quant.py`) |
| `code/runtime/` | Plain-C batch-1 runtime for the students, float32 and NEON int8 (`student_bench.c`, `bench.py`) |
| `demo/` | Live demo: Kalshi BTC live-trading replay (`demo/kalshi/index.html`) |
| `code/run_overnight.sh` | Low-priority queue for the long GPU runs |
| `code/analysis/` | Figures (`plot_baselines.py`, `plot_learning_curve.py`) |
| `research/` | Literature notes and the implementation plan |
| `Propsoal.md` | Initial project proposal (superseded by `research/implementation_plan.md`) |
| `ProgressTracker.md` | Dated progress log |

## 5. Re-implementation Details

- **Approach:** (1) reproduce DeepLOB on FI-2010 (done, `deeplob_reproduction/`); (2) rebuild the full Nasdaq order book from raw ITCH messages and predict the direction of the next mid change at every best bid/ask update, one model pooled across stocks (the first 100 ms / 1-10 s grid target carried almost no signal); (3) train DeepLOB on the raw 100-update window as the slow teacher; (4) distil it into a small student; (5) measure every model's batch-1 latency; (6) charge that latency in a simple market-making simulator, sweeping own and rival latency.
- **Models:** queue-imbalance rule, logistic regression and LightGBM baselines; DeepLOB (61.6k params, 24.5M FLOPs per prediction) and a large MLP as teachers; a 4.6k-parameter MLP student (direct vs distilled). DeepLOB is small in parameters but slow: its LSTM runs 100 steps in sequence.
- **Simulator (`code/sim/latency_sim.py`):** at each decision the model predicts the next mid move and pulls the quote about to be run over: +1 tick if right and in time, -c ticks if wrong and in time, 0 if the move came first. Time to the next move is taken from the data; an optional rival reacting after R us takes correct opportunities first. One lot, non-reactive replay, no queue position or fees: it shows the latency effect, not realistic PnL. hftbacktest remains an optional, more realistic check.
- **Datasets:** FI-2010; free Nasdaq TotalView-ITCH 5.0 files for Dec 8-12 2025 (QQQ + two mid-liquidity stocks). See `data/README.md`.
- **Evaluation metrics:** accuracy, AUC, macro-F1; batch-1 inference latency (p50/p99, CPU and GPU); simulated ticks saved per 1,000 decisions vs total latency, with and without a rival.
- **Challenges / modifications to the original:** unsmoothed labels (smoothed FI-2010-style labels leak future prices); chronological day-level splits; latency charged per model.

## 6. Reproduction Steps

```bash
git clone https://github.com/jfanshawe2/DeepLearningAI.git && cd DeepLearningAI
pip install -r requirements.txt
export HFT_DATA_DIR=/path/to/external/drive/hft_data      # ~50 GB free needed for the raw week
bash code/run_pipeline.sh                                  # download, parse, rebuild books, features
python code/models/baselines.py                            # linear + LightGBM baselines -> results/baselines/
python code/data/book_events.py 2025-12-08 2025-12-09 2025-12-10 2025-12-11 2025-12-12   # event-time books (10 levels)
python code/data/features_event.py 2025-12-08 2025-12-09 2025-12-10 2025-12-11 2025-12-12
python code/models/latency.py --family torch && python code/models/latency.py --family lgbm
python code/models/train_deeplob_itch.py                   # DeepLOB on Nasdaq (~4 h on an M1 Max GPU)
python code/models/save_predictions.py --family trees && python code/models/save_predictions.py --family mlp
python code/models/distill.py --stage teacher_lgbm && python code/models/distill.py --stage distill
python code/models/distill_raw.py --stage build && python code/models/distill_raw.py --stage train
python code/sim/latency_sim.py                             # -> results/sim/latency_sim.{json,png}
```

DeepLOB on FI-2010: see [deeplob_reproduction/README.md](deeplob_reproduction/README.md).

- **Compute requirements:** any recent laptop. Developed on an Apple M1 Max (64 GB RAM). Parsing is ~5 min per day; baselines take minutes; DeepLOB training ~2-4 h on the Apple GPU.

## 7. Results / Insights

**DeepLOB reproduction (2026-11-16/18).** FI-2010 Setup 2, weighted F1 82.1 / 72.4 / 78.6 (mean of 3 seeds) vs
the paper's 83.4 / 72.8 / 80.4 at k = 10 / 20 / 50; with the paper's z-score files 82.3 / 72.9 (k = 50 to re-run). Details, gap analysis and run instructions:
[deeplob_reproduction/README.md](deeplob_reproduction/README.md).

![DeepLOB reproduction](deeplob_reproduction/results/fi2010_vs_paper.png)

**Baselines (2026-11-03)**, pooled over QQQ, PYPL and NVDA, test day Dec 12 2025. Full write-up: [results/baseline_results.md](results/baseline_results.md).

| Horizon | Majority class | Logistic | LightGBM | MLP small (4.5k) | MLP large (413k) |
|---|---|---|---|---|---|
| 1 s | 0.18 | 0.53 | 0.54 | 0.53 | 0.53 |
| 5 s | 0.20 | 0.47 | 0.48 | 0.47 | 0.46 |
| 10 s | 0.21 | 0.43 | 0.42 | 0.42 | 0.40 |

*(macro-F1, down / flat / up)*

![Baseline comparison](results/baseline_comparison.png)

All learned models tie, and the large MLP is never better than the small one. Most of the gain is in predicting
*whether* the mid moves, not its direction (directional accuracy 0.53 at 1 s).

**Event-time target (2026-11-03).** Predicting the direction of the *next* mid change, sampled at every best
bid/ask update, lifts test accuracy to 0.66 (LightGBM 0.663, MLP 0.657, logistic 0.638, one-feature
queue-imbalance rule 0.626). Training on 1 → 3 days adds only 0.2–0.4 points. Model size still makes no
difference. The next mid change arrives a median 2–26 ms later for QQQ and NVDA, so latency matters directly.
Write-up: [results/event_time_results.md](results/event_time_results.md).

![Learning curve](results/learning_curve.png)

**Inference latency (2026-11-16)**, batch 1, Apple M1 Max (`results/latency/latency.json`): student MLP 0.011 ms,
LightGBM ~0.027 ms (incl. Python call), large MLP 0.03 ms, DeepLOB 1.8-2.1 ms on one CPU thread and ~5 ms on the
GPU one at a time; batched on the GPU DeepLOB is 0.19 ms per prediction, matching the paper's 0.253 ms. For 45% of
QQQ decision rows the next mid change arrives within 2 ms, i.e. before DeepLOB's answer; for the student, 2%.

**DeepLOB on Nasdaq + latency simulator (2026-11-16).** On the test day DeepLOB (raw book) reaches 0.663
accuracy, tying LightGBM (0.663, hand-made features) and beating the small MLP (0.657) by 0.66 points
[95% CI +0.50, +0.82]; averaging DeepLOB and LightGBM gives 0.671. But charged its 1.76 ms CPU inference in the
simulator, DeepLOB keeps about half the small MLP's value at co-located speeds (228 vs 455 ticks saved per 1,000
decisions at 10 us own latency); only FPGA-class inference (estimated) would let its edge pay. Write-up:
[results/deeplob_itch_results.md](results/deeplob_itch_results.md).

![Latency simulator](results/sim/latency_sim.png)

**Distillation (2026-11-16).** Training the same 4.6k-parameter MLP on LightGBM's (cross-fitted) soft labels
lifts it from 0.657 to 0.662 test accuracy (3 seeds, ranges do not overlap), closing ~80% of the gap to
LightGBM at 10 us instead of 27 us; in the simulator it becomes the best CPU model at every own latency up to
~1 ms. DeepLOB as teacher helps far less (0.658): its edge comes from raw-book patterns the student's features
cannot express, so the most accurate teacher is not the most useful one. Write-up:
[results/distill_results.md](results/distill_results.md).

**Students with a raw-book window (2026-11-17).** Giving the student the last 10 book updates (top 5 levels) as
well as the features lets it absorb DeepLOB's edge: a distilled 8.4k-parameter tiny conv reaches 0.665 test
accuracy, above both LightGBM (0.663) and DeepLOB (0.663), and the DeepLOB + LightGBM teacher, worst for the
features-only student, becomes the best. In PyTorch its 22 us inference still costs more than the accuracy
gains at co-located speeds; a C implementation (all students need < 0.03 MFLOPs) is the next step.

**Distillation and fine-tuning: every method in one place (2026-12-05).** Three students x three teachers x two
mixing weights, raw-book inputs, pre-training on 16 other stocks + fine-tuning, and compression-aware retraining,
with test and out-of-sample accuracy: [results/training_methods.md](results/training_methods.md).

![DeepLOB baseline and distilled students](results/distillation.png)

**Seven distillation methods (2026-12-07).** Temperature, logit matching, FitNets, born-again, teacher-labelled extra
data, a latency-matched teacher and tree students. Only methods that give the student more information help:
teacher-labelled extra data lifts Mini-DeepLOB (the tiny conv student) to 0.6670 test / 0.6620 untouched, and FitNets
+0.12; the rest change nothing. Details: [results/training_methods.md](results/training_methods.md).

**Deep-learning diagnostics (2026-12-08).** The distilled students are better calibrated than DeepLOB (ECE 0.2-0.7
vs 1.6-2.1 points). A toy model shows why soft labels help on noisy outcomes. The Feature MLP sits within 0.002 log-loss of
its scaling floor, while Mini-DeepLOB is still improving with size. The most predictable moves (80% accuracy) come within
1 ms of an update, faster than DeepLOB can answer. Write-up: [results/diagnostics.md](results/diagnostics.md).

**Distillation x compression and why KD works here (2026-12-07).** A binary vs 3-class test (same rows, horizon and
teacher) rejects the "dark knowledge" explanation: KD gains are larger with 2 classes than with 3, and temperature never
matters. On order-book data distillation acts as label denoising. Self-distillation after pruning helps slightly at
high sparsity, but not for int8 / int4 QAT. A few hundred weights tied to 10 ms order flow and level-1 queue
imbalance carry most of the accuracy. Write-up: [results/distill_advanced.md](results/distill_advanced.md).

**Market-maker rules (2026-12-07).** Adding one rule (quote only when the spread is >= 2 ticks) turns the
front-of-queue models profitable on the untouched days: +$4.9-8.0k/day for the fast students and LightGBM vs +$3.2k
for DeepLOB, -$2.6k for random and -$8.9k for no model. At the back of the queue no model (+$3.8k) beats every model. A
volatility pause and confidence threshold tuned on validation overfit and hurt out of sample. The profit rests mostly
on one day (Jun 12) and the test day stays negative. Paired block-bootstrap 95% CIs: every model beats random; students vs DeepLOB is
not significant on 4 days. DeepLOB optimised in ONNX Runtime runs in 0.49 ms (vs 1.76 ms PyTorch). Write-up: [results/pnl_results.md](results/pnl_results.md).

**Base PnL backtest (2026-12-05).** Market making 1 lot at the touch with fills from real displayed trades and a 1 s
mark-out: the naive maker loses money; a random-side control recovers most of the gain from pulling quotes; near the
front of the queue the models add $7-13k/day over it and the fast students beat DeepLOB on all 4 untouched days; at
the back of the queue no model beats random. Write-up: [results/pnl_results.md](results/pnl_results.md).

**Optimisation, out-of-sample check and fine-tuning (2026-12-04/05).** Full write-up:
[results/optimisation_results.md](results/optimisation_results.md).
- Untouched days (Dec 16-18 2025, Jun 12 2026, 3.2M rows) confirm the test-day ranking; six months later every
  model loses 2-3 points.
- In plain C the distilled students run in 0.3-1.5 µs (vs 10-22 µs in TorchScript); the distilled tiny conv is
  more accurate than DeepLOB at 1/1,000-1/3,000 of its latency.
- Lottery-ticket pruning keeps only 17-21% of weights at no accuracy cost; int8 costs ≤ 0.07 points once the first
  layer's input range is clipped (chosen on validation). Cascades, SmoothQuant-style scaling and multi-stock
  pre-training did not help.

![Accuracy vs latency](results/pareto.png)

## 8. Conclusion

- **Reproduction:** DeepLOB's FI-2010 result (Table II) reproduces within 0.4-1.7 F1 points, including the paper's dip at k = 20.
- **On recent Nasdaq data DeepLOB is accurate but slow:** 66.3% next-move accuracy, tied with LightGBM, at 1.76 ms per
  forecast on one CPU core. 35% of mid moves come within 1 ms of a book update, so on 39% of moves the price has already
  moved before DeepLOB answers.
- **Distillation keeps the accuracy at ~1/1,000 of the latency:** a distilled 8.4k-weight Mini-DeepLOB reaches 66.5-66.7%
  (above its teacher) in 1.5 µs in plain C, 0.6 µs pruned + int8. Of the methods tried, only those that give the student
  more probability information help (soft labels, teacher-labelled extra data, FitNets); temperature, logit matching and
  born-again add nothing, and a binary vs 3-class test shows the gain is label denoising, not "dark knowledge".
- **Speed pays in the replay:** quoting only at spreads of 2+ ticks, the fast students out-earn DeepLOB on 4 untouched days
  (+$19.7-22.8k vs +$12.8k, 1 lot, before fees); every model beats a random control (95% CI), students vs DeepLOB is within noise.
- **Limits:** with a 61k-weight teacher and 3 training days there is little to distil; on a 36.6M-weight live trading
  ensemble (Kalshi BTC, shown in the demo) the distilled 9M student keeps ~99% of forecast quality but trades worse, and
  deciding every millisecond with the ensemble beats adding the student's faster cancels. Distil for speed when the signal
  decays faster than the time you save.
- **Lessons:** measure latency one forecast at a time on the target hardware; judge trading on fill quality (markouts)
  rather than settled P&L, which is dominated by inventory luck over a few days; keep untouched days for the final check.

## 9. References

1. Z. Zhang, S. Zohren, S. Roberts. DeepLOB: Deep convolutional neural networks for limit order books. *IEEE Transactions on Signal Processing* 67(11), 2019. arXiv:1808.03668.
2. A. Ntakaris, M. Magris, J. Kanniainen, M. Gabbouj, A. Iosifidis. Benchmark dataset for mid-price forecasting of limit order book data with machine learning methods (FI-2010). *Journal of Forecasting* 37(8), 2018.
3. G. Hinton, O. Vinyals, J. Dean. Distilling the knowledge in a neural network. arXiv:1503.02531, 2015.
4. C. Buciluă, R. Caruana, A. Niculescu-Mizil. Model compression. *KDD*, 2006.
5. J. Ba, R. Caruana. Do deep nets really need to be deep? *NeurIPS*, 2014.
6. A. Romero et al. FitNets: Hints for thin deep nets. *ICLR*, 2015.
7. T. Furlanello et al. Born-again neural networks. *ICML*, 2018.
8. J. Frankle, M. Carbin. The lottery ticket hypothesis: Finding sparse, trainable neural networks. *ICLR*, 2019.
9. S. T. Sreenivas et al. LLM pruning and distillation in practice: The Minitron approach. arXiv:2408.11796, 2024.
10. G. Ke et al. LightGBM: A highly efficient gradient boosting decision tree. *NeurIPS*, 2017.
11. A. Paszke et al. PyTorch: An imperative style, high-performance deep learning library. *NeurIPS*, 2019.
12. ONNX Runtime (Microsoft), https://onnxruntime.ai.
13. Nasdaq TotalView-ITCH 5.0 specification and sample data, https://www.nasdaqtrader.com.

## 10. Acknowledgements

This work was completed as part of the STAT UN3108 Applied Deep Learning and AI course at Columbia University (Fall 2026), taught by Kenta Takatsu and Chen Wang.
