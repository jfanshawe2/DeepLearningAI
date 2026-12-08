# Distillation x compression, binary vs 3-class, weight importance

## Prune -> distil, mlp (dense test 0.6620)

| hidden units kept | weights kept | no fine-tune | hard labels | original KD target | self-distil (Minitron) |
|---|---|---|---|---|---|
| 50% [32, 16] | 39% | 0.5526 | 0.6605 / 0.6551 | 0.6608 / 0.6557 | 0.6606 / 0.6557 |
| 30% [19, 10] | 21% | 0.5561 | 0.6578 / 0.6525 | 0.6585 / 0.6530 | 0.6592 / 0.6532 |
| 15% [10, 5] | 10% | 0.5165 | 0.6543 / 0.6502 | 0.6548 / 0.6506 | 0.6552 / 0.6507 |

## QAT + distillation, mlp (float test 0.6620)

| bits | PTQ | QAT hard | QAT original KD | QAT self-distil |
|---|---|---|---|---|
| int8 | 0.6613 | 0.6613 / 0.6568 | 0.6614 / 0.6569 | 0.6612 / 0.6565 |
| int4 | 0.5984 | 0.6341 / 0.6279 | 0.6338 / 0.6280 | 0.6321 / 0.6267 |

## Prune -> distil, raw_conv (dense test 0.6652)

| hidden units kept | weights kept | no fine-tune | hard labels | original KD target | self-distil (Minitron) |
|---|---|---|---|---|---|
| 50% [4, 4, 32, 16] | 34% | 0.6092 | 0.6634 / 0.6569 | 0.6631 / 0.6572 | 0.6638 / 0.6581 |
| 30% [2, 2, 19, 10] | 16% | 0.5466 | 0.6589 / 0.6528 | 0.6588 / 0.6531 | 0.6592 / 0.6535 |
| 15% [1, 1, 10, 5] | 7% | 0.5204 | 0.6568 / 0.6495 | 0.6572 / 0.6502 | 0.6578 / 0.6513 |

## QAT + distillation, raw_conv (float test 0.6652)

| bits | PTQ | QAT hard | QAT original KD | QAT self-distil |
|---|---|---|---|---|
| int8 | 0.6648 | 0.6658 / 0.6595 | 0.6651 / 0.6594 | 0.6648 / 0.6592 |
| int4 | 0.6329 | 0.6505 / 0.6444 | 0.6508 / 0.6455 | 0.6509 / 0.6454 |

## Binary vs 3-class

Teacher: {"test": {"acc3": 0.5098751217784075, "acc_binary": 0.6660165780998119}, "dark_3class": {"off_top_mass": 0.4799773097038269, "rest_entropy_bits": 0.9306831955909729, "rest_entropy_max_bits": 1.0, "teacher_train_acc": 0.5076987027528822}, "dark_binary": {"off_top_mass": 0.3218451738357544, "rest_entropy_bits": 0.0, "rest_entropy_max_bits": 0.0, "teacher_train_acc": 0.6732654329842681}}

| student | task | direct | KD tau 1 | KD tau 2 | KD tau 4 | logit matching |
|---|---|---|---|---|---|---|
| mlp | binary | 0.6585 | 0.6634 | 0.6638 | 0.6642 | 0.6652 |
| mlp | 3class | 0.5046 | 0.5072 | 0.5071 | 0.5070 | 0.5077 |
| raw_conv | binary | 0.6620 | 0.6653 | 0.6656 | 0.6650 | 0.6660 |
| raw_conv | 3class | 0.5077 | 0.5090 | 0.5089 | 0.5089 | 0.5085 |
