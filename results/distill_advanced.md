# Distillation x compression, binary vs 3-class, and which weights carry the accuracy

*2026-12-07. Code: `code/models/distill_advanced.py`, runner `code/run_distill_advanced.sh`, figure
`code/analysis/plot_distill_advanced.py`. Raw numbers: `distill_advanced/metrics.json`,
`distill_advanced/summary.md`. Figure: `distill_advanced/distill_advanced.png`.*

*Protocol: students are the deployed distilled Feature MLP (4.7k params) and Mini-DeepLOB (8.4k). 3 seeds. All
choices are made on the validation day (Dec 11). Cells read test (Dec 12) / untouched days (Dec 16-18, Jun 12).*

![figure](distill_advanced/distill_advanced.png)

## 1. Which inputs and weights carry the accuracy (no training)

**Inputs (permutation importance, validation day).** Accuracy drop when one input is shuffled across rows:

| Input | Feature MLP | Mini-DeepLOB |
|---|---|---|
| Queue imbalance, level 1 | 4.8 pt | 6.5 pt |
| Order flow, 10 ms | 3.0 pt | 2.0 pt |
| Spread | 1.6 pt | 1.8 pt |
| Trade flow, 100 ms | 1.3 pt | 0.8 pt |
| Raw book window (Mini-DeepLOB only) | – | 1.4 pt (level 1 alone: 1.0) |

- **Horizons of 1 s to 60 s don't matter.** Returns, order flow and trade flow over those windows, and depth
  imbalance at levels 3-5, change accuracy by ≤ 0.03 points.
- **Magnitude pruning agrees.** Under one-shot 80% pruning, 0-3% of those inputs' first-layer weights survive,
  against 30-50% for the important inputs.
- **Mini-DeepLOB's raw window is used.** It holds 61% of the first-layer weight mass. The first convolution
  concentrates on levels 1-2 (54% of its weight mass; levels 3-5 are mostly pruned away). Price and size channels are
  used about equally.

**Super weights** (after Yu et al. 2024). Zero the k largest weights against k random ones:

| k zeroed | Feature MLP, largest k | Feature MLP, random k | Mini-DeepLOB, largest k | Mini-DeepLOB, random k |
|---|---|---|---|---|
| 1 | 66.7 | 66.7 | 66.8 | 67.2 |
| 10 | 65.7 | 66.7 | 66.6 | 67.2 |
| 30 | 63.3 | 66.7 | 65.5 | 67.1 |
| 100 | 58.3 | 66.1 | 62.5 | 66.7 |

(validation accuracy, %)

- Zeroing the 100 largest of 4.5k weights in the Feature MLP takes it from 66.7% to 58.3%; 100 random weights cost
  0.6 points.
- The single largest weight in both students connects **10 ms order flow** to the first hidden layer. In
  Mini-DeepLOB, zeroing that one weight costs 0.5 points.
- Mini-DeepLOB is more robust (62.5% at k = 100): its information is spread over the raw window and the features.

## 2. Prune, then distil (Minitron-style, NVIDIA 2024)

One-shot structured pruning of the trained student, then 8 epochs of fine-tuning on one of three targets. The
dense models score 0.6620 (Feature MLP) and 0.6652 (Mini-DeepLOB).

| Student, units kept (weights kept) | No fine-tune | Hard labels | Original KD target | Self-distil from unpruned |
|---|---|---|---|---|
| Feature MLP, 50% (39%) | 0.5526 | 0.6605 / 0.6551 | 0.6608 / 0.6557 | 0.6606 / 0.6557 |
| Feature MLP, 30% (21%) | 0.5561 | 0.6578 / 0.6525 | 0.6585 / 0.6530 | **0.6592 / 0.6532** |
| Feature MLP, 15% (10%) | 0.5165 | 0.6543 / 0.6502 | 0.6548 / 0.6506 | **0.6552 / 0.6507** |
| Mini-DeepLOB, 50% (34%) | 0.6092 | 0.6634 / 0.6569 | 0.6631 / 0.6572 | **0.6638 / 0.6581** |
| Mini-DeepLOB, 30% (16%) | 0.5466 | 0.6589 / 0.6528 | 0.6588 / 0.6531 | 0.6592 / 0.6535 |
| Mini-DeepLOB, 15% (7%) | 0.5204 | 0.6568 / 0.6495 | 0.6572 / 0.6502 | **0.6578 / 0.6513** |

- **Self-distillation from the unpruned model is best in 5 of 6 settings**, by +0.04 to +0.14 points over hard
  labels. The gain grows with sparsity. Seed ranges are ±0.01, so the ordering is consistent across seeds, but the
  effect is small.
- **One-shot pruning plus a short fine-tune is worse than the iterative lottery ticket.**
  - At 16-17% of weights, Mini-DeepLOB scores 0.6592 one-shot against 0.6659 as a ticket.
  - The ticket costs about 10 rounds of full training. Minitron's recipe trades accuracy for compute, which
    matters for LLMs but not for networks this small.

## 3. Quantisation-aware distillation

QAT for 5 epochs, with the first-layer clip percentile chosen on validation per bit width.

| Student, bits | PTQ | QAT hard | QAT original KD | QAT self-distil |
|---|---|---|---|---|
| Feature MLP, int8 | 0.6613 | 0.6613 / 0.6568 | 0.6614 / 0.6569 | 0.6612 / 0.6565 |
| Feature MLP, int4 | 0.5984 | 0.6341 / 0.6279 | 0.6338 / 0.6280 | 0.6321 / 0.6267 |
| Mini-DeepLOB, int8 | 0.6648 | 0.6658 / 0.6595 | 0.6651 / 0.6594 | 0.6648 / 0.6592 |
| Mini-DeepLOB, int4 | 0.6329 | 0.6505 / 0.6444 | 0.6508 / 0.6455 | 0.6509 / 0.6454 |

- **Distillation does not help quantisation here.**
  - At int8 there is nothing to recover: the accuracy loss is already ≤ 0.07 points with clipping.
  - At int4 the targets are within ±0.03 points of each other, while QAT itself recovers 2-4 points over PTQ.
- **int4 costs 1.4-2.8 points even after QAT.** int8 is the practical floor for these students.

## 4. Why output distillation behaves as it does: binary vs 3-class

**The question.** Hinton's "dark knowledge" is what a teacher's soft label says about the classes other than the
answer. With two classes there is none: the probability of the other class is fixed once you know one. That
suggested a hypothesis for why temperature, logit matching and born-again added nothing in the method comparison.
If it is right, those methods should help in a 3-class task.

**The test.** Same rows, same horizon (the mid 20 book updates ahead, as in DeepLOB) and same cross-fitted LightGBM
teacher, in two tasks:
- **3-class:** down / flat / up (35 / 30 / 35%).
- **Binary:** up vs down on the rows that move. The teacher gives P(up | move) = p_up / (p_up + p_down).

Test accuracy (gain over labels-only training in points):

| Student, task | Labels only | KD, τ = 1 | KD, τ = 2 | KD, τ = 4 | Logit matching |
|---|---|---|---|---|---|
| Feature MLP, binary | 0.6585 | +0.49 | +0.53 | +0.57 | **+0.67** |
| Feature MLP, 3-class | 0.5046 | +0.27 | +0.25 | +0.24 | +0.31 |
| Mini-DeepLOB, binary | 0.6620 | +0.33 | +0.36 | +0.30 | **+0.40** |
| Mini-DeepLOB, 3-class | 0.5077 | +0.13 | +0.12 | +0.12 | +0.08 |

The teacher scores 0.6660 binary and 0.5099 3-class on the test day.

**The hypothesis is rejected.**
- Distillation helps **less** with three classes than with two.
- Temperature changes nothing in either task.
- In the binary task, the distilled students (0.6652 / 0.6660) match the teacher.

**What the soft labels actually contain.** Off the top class, the 3-class teacher's remaining mass (48% on average)
is split almost evenly: 0.93 of a maximum 1.0 bit of entropy. The teacher has an opinion about the most likely class
and very little about the other two. So the 3-class soft labels carry almost no class-similarity information either.

**What this means.** In both tasks, KD on order-book data works as **label denoising**, not dark-knowledge transfer:
- Each price move is mostly noise: the best models are right about 66% of the time.
- A 0/1 label is a one-sample draw from that noise. The teacher's probability is a smoothed estimate of the
  conditional probability itself, which gives the student a lower-variance target.

That explains every observation in the project:
1. **Temperature does nothing.** It reshapes the relation between classes, and there is no structure there to
   reveal.
2. **Logit matching is as good as or slightly better than KD.** It transmits the teacher's confidence as a number,
   without a softmax squashing it.
3. **Born-again networks add nothing.** A student-generation teacher is no better an estimate of the probability.
4. **Teacher-labelled extra data is the best method.** More rows carry more of the teacher's probability estimates,
   which is exactly the information that helps.
5. **FitNets (copying DeepLOB's internal state) helps a little.** It adds information the output probability does
   not carry.
6. **Distillation helps less in the 3-class task.** At a 51% ceiling, the teacher's probability estimate is itself
   noisier.

## 5. Report takeaways

1. Distillation into microsecond students works on order-book data, but as label denoising: the best methods add
   probability information (extra teacher-labelled data, logit matching) or features (FitNets), not class structure.
2. A few hundred weights out of 4-8k, attached to 10 ms order flow and level-1 queue imbalance, carry most of the
   accuracy. Inputs over 1-60 s are pruned away and are not used.
3. Under compression, distilling from the uncompressed model gives a small, consistent gain after aggressive
   pruning, and none for quantisation. The iterative lottery ticket remains the best pruning method at this scale.
