# Distillation Learning for HFT

STAT UN3108: Applied Deep Learning and AI, Columbia University, Fall 2026 · **Jack Fanshawe** (sole member)

## 1. Introduction

We reproduce **DeepLOB** (Zhang, Zohren & Roberts, *IEEE Trans. Signal Processing*, 2019), a CNN + inception + LSTM model
that predicts mid-price direction from raw limit-order-book data, and ask whether it is fast enough to use in market
making. It is not (1.76 ms per forecast on a CPU core, while 35% of price moves come within 1 ms), so we distil it into
microsecond students and test whether they keep its accuracy and make money in a replayed market.

## 2. Live Demo

Kalshi BTC live-trading replay, the demo shown in the presentation: open [`demo/kalshi/index.html`](demo/kalshi/index.html)
in Chrome (no install). It shows a 36.6M-weight forecasting ensemble and its distilled 9M student trading 15-minute bitcoin
contracts; see [`demo/README.md`](demo/README.md). Market data and strategy code for that project are private.

## 3. Chosen Result

DeepLOB on the **FI-2010** benchmark, Setup 2 (train days 1-7, test days 8-10), horizons k = 10, 20, 50: the paper's
**Table II** (weighted F1 83.4 / 72.8 / 80.4%). It is the paper's headline evidence that a deep model on the raw book beats
feature-based models.

## 4. GitHub Contents

| Path | Contents |
|---|---|
| `deeplob_reproduction/` | DeepLOB on FI-2010: model, training script, results, own README |
| `code/data/` | Nasdaq ITCH download, parser, order-book rebuild, features |
| `code/models/` | Baselines, DeepLOB on Nasdaq, students, distillation methods, latency benchmarks |
| `code/compress/`, `code/runtime/` | Pruning and int8; plain-C runtime for the students |
| `code/sim/` | Market-making PnL backtest and bootstrap |
| `results/` | Figures and write-ups for every experiment |
| `slides/` | Deck builder and figures; `poster/` holds the presented slides as PDF |
| `demo/kalshi/` | The live demo |
| `report/` | Two-page report |

## 5. Re-implementation Details

- **Data:** FI-2010 (5 Finnish stocks, 10 days, 2010); Nasdaq TotalView-ITCH for QQQ, PYPL, NVDA: train Dec 8-10 2025,
  validate Dec 11, test Dec 12, untouched Dec 16-18 2025 and Jun 12 2026 (never used for any choice).
- **Nasdaq task:** direction of the next mid-price change at every book update, from the last 100 updates × 10 levels.
- **Students:** Feature MLP (4,654 weights, 34 order-flow features) and Mini-DeepLOB (8,414 weights, small convolutions on
  the last 10 updates), trained on α · CE(label) + (1 − α) · CE(teacher), α = 0.5, teachers DeepLOB and LightGBM.
- **Also tested:** temperature, logit matching, FitNets, born-again, teacher-labelled extra data, lottery-ticket pruning,
  int8 and quantisation-aware training, binary vs 3-class labels, pre-training + fine-tuning.
- **Trading test:** quote 1 lot at the best bid and ask, each model acting after its own latency, fills from real trades,
  1 s mark-out, no fees; paired 30-minute block bootstrap for confidence intervals.
- **Metrics:** accuracy and weighted F1, batch-1 latency on one CPU core (Apple M1 Max), $ per day.

## 6. Reproduction Steps

```bash
git clone https://github.com/jfanshawe2/DeepLearningAI.git && cd DeepLearningAI
pip install -r requirements.txt
python deeplob_reproduction/train_fi2010.py --k 10           # FI-2010 reproduction (see its README for data)
export HFT_DATA_DIR=/path/to/hft_data                         # ~50 GB free for the raw Nasdaq files
bash code/run_pipeline.sh                                     # download, parse, rebuild books, features
python code/models/train_deeplob_itch.py                      # DeepLOB on Nasdaq (~2-4 h, Apple GPU)
python code/models/distill_raw.py --stage build && python code/models/distill_raw.py --stage train
python code/sim/pnl_backtest.py && python code/sim/pnl_bootstrap.py
```

Runs on a laptop (developed on an M1 Max, 64 GB RAM). Per-experiment commands are in each `results/*.md` write-up.

## 7. Results / Insights

| Model | Weights | Test acc. | Untouched | Latency |
|---|---|---|---|---|
| DeepLOB (teacher) | 61,490 | 66.3% | 65.8% | 1,764 µs |
| LightGBM (teacher) | 386 trees | 66.3% | 65.9% | 27 µs |
| Feature MLP, distilled | 4,654 | 66.2% | 65.7% | 0.49 µs |
| Mini-DeepLOB, distilled + extra teacher data | 8,414 | **66.7%** | **66.2%** | 1.53 µs |

- **Reproduction:** FI-2010 weighted F1 82.1 / 72.4 / 78.6 (3 seeds) vs 83.4 / 72.8 / 80.4 in the paper
  ([details](deeplob_reproduction/README.md)).
- **Distillation** keeps DeepLOB's accuracy at ~1/1,000 of its latency; it works by denoising labels, not "dark knowledge"
  ([methods](results/training_methods.md), [why](results/distill_advanced.md)).
- **Trading** (4 untouched days, 2-tick rule): students +$19.7-22.8k vs DeepLOB +$12.8k; every model beats random (95% CI),
  students vs DeepLOB within noise ([PnL](results/pnl_results.md)).

![Accuracy vs latency](results/pareto.png)

## 8. Conclusion

Distillation turns an accurate but slow order-book model into a microsecond student with the same accuracy, and the speed
pays where prices move within milliseconds. With a small teacher and three days of data there is little more to gain; on a
large live ensemble with slow-decaying signals, accuracy beats the student's speed. Distil for speed when the signal decays
faster than the time you save.

## 9. References

1. Z. Zhang, S. Zohren, S. Roberts. DeepLOB: Deep convolutional neural networks for limit order books. *IEEE TSP* 67(11), 2019.
2. A. Ntakaris et al. Benchmark dataset for mid-price forecasting of limit order book data (FI-2010). *J. Forecasting*, 2018.
3. G. Hinton, O. Vinyals, J. Dean. Distilling the knowledge in a neural network. arXiv:1503.02531, 2015.
4. C. Buciluă, R. Caruana, A. Niculescu-Mizil. Model compression. *KDD*, 2006.
5. A. Romero et al. FitNets: Hints for thin deep nets. *ICLR*, 2015.
6. T. Furlanello et al. Born-again neural networks. *ICML*, 2018.
7. J. Frankle, M. Carbin. The lottery ticket hypothesis. *ICLR*, 2019.
8. S. T. Sreenivas et al. LLM pruning and distillation in practice: the Minitron approach. arXiv:2408.11796, 2024.
9. G. Ke et al. LightGBM. *NeurIPS*, 2017. · A. Paszke et al. PyTorch. *NeurIPS*, 2019. · ONNX Runtime.
10. Nasdaq TotalView-ITCH 5.0 specification and sample data.

## 10. Acknowledgements

Completed for STAT UN3108 Applied Deep Learning and AI at Columbia University (Fall 2026), taught by Kenta Takatsu and
Chen Wang.
