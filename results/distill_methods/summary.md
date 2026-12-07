# Distillation methods comparison

Test accuracy (Dec 12), mean of 3 seeds [min, max]; untouched days (Dec 16-18, Jun 12) mean; validation loss used for selection. Latency rows are scored against y_L (the move after t + L).

| Student | Method | Test acc | Untouched | Val loss |
|---|---|---|---|---|
| Small MLP | trained alone (no teacher) | 0.6569 | | |
| Small MLP | kd_tau1 | 0.6616 [0.6613, 0.6617] | 0.6567 | 0.60136 |
| Small MLP | kd_tau2 | 0.6618 [0.6617, 0.6621] | 0.6568 | 0.60138 |
| Small MLP | kd_tau4 | 0.6617 [0.6617, 0.6617] | 0.6569 | 0.60131 |
| Small MLP | logit | 0.6620 [0.6618, 0.6621] | 0.6566 | 0.60161 |
| Small MLP | born_again_g2 | 0.6611 [0.6599, 0.6619] | 0.6561 | 0.60172 |
| Small MLP | latency0.1ms_std | 0.6222 [0.6221, 0.6225] | 0.6122 | 0.60138 |
| Small MLP | latency0.1ms_direct_L | 0.6177 [0.6175, 0.6179] | 0.6079 | 0.64806 |
| Small MLP | latency0.1ms_kd_L_lgbm | 0.6206 [0.6194, 0.6216] | 0.6110 | 0.64597 |
| Small MLP | latency1ms_std | 0.5535 [0.5534, 0.5536] | 0.5511 | 0.60133 |
| Small MLP | latency1ms_direct_L | 0.5534 [0.5517, 0.5548] | 0.5537 | 0.68483 |
| Small MLP | latency1ms_kd_L_lgbm | 0.5543 [0.5536, 0.5550] | 0.5546 | 0.68463 |
| Small MLP | extra_data | 0.6623 [0.6621, 0.6624] | 0.6577 | 0.60057 |
| Small MLP | latency1ms_kd_L_deeplob | 0.5534 [0.5526, 0.5540] | 0.5541 | 0.68467 |
| Tiny conv | trained alone (no teacher) | 0.6611 | | |
| Tiny conv | kd_tau1 | 0.6644 [0.6636, 0.6657] | 0.6591 | 0.59744 |
| Tiny conv | kd_tau2 | 0.6644 [0.6634, 0.6655] | 0.6593 | 0.59745 |
| Tiny conv | kd_tau4 | 0.6647 [0.6644, 0.6653] | 0.6598 | 0.59735 |
| Tiny conv | logit | 0.6646 [0.6635, 0.6653] | 0.6597 | 0.59741 |
| Tiny conv | fitnets_b0.1 | 0.6656 [0.6649, 0.6662] | 0.6606 | 0.59546 |
| Tiny conv | fitnets_b1 | 0.6623 [0.6613, 0.6631] | 0.6574 | 0.60007 |
| Tiny conv | born_again_g2 | 0.6650 [0.6641, 0.6657] | 0.6595 | 0.59705 |
| Tiny conv | latency0.1ms_std | 0.6236 [0.6226, 0.6248] | 0.6135 | 0.59744 |
| Tiny conv | latency0.1ms_direct_L | 0.6207 [0.6203, 0.6211] | 0.6108 | 0.64500 |
| Tiny conv | latency0.1ms_kd_L_lgbm | 0.6237 [0.6234, 0.6243] | 0.6142 | 0.64285 |
| Tiny conv | latency1ms_std | 0.5538 [0.5533, 0.5543] | 0.5514 | 0.59737 |
| Tiny conv | latency1ms_direct_L | 0.5531 [0.5521, 0.5539] | 0.5536 | 0.68451 |
| Tiny conv | latency1ms_kd_L_lgbm | 0.5551 [0.5543, 0.5556] | 0.5555 | 0.68409 |
| Tiny conv | extra_data | 0.6670 [0.6657, 0.6676] | 0.6620 | 0.59473 |
| Tiny conv | latency1ms_kd_L_deeplob | 0.5554 [0.5551, 0.5555] | 0.5553 | 0.68424 |
| Tree (15 leaves) | hard | 0.6614 [0.6611, 0.6615] | 0.6576 | 0.60107 |
| Tree (15 leaves) | soft_ens | 0.6610 [0.6609, 0.6611] | 0.6567 | 0.60164 |
| Tree (15 leaves) | soft_deeplob | 0.6595 [0.6593, 0.6597] | 0.6555 | 0.60269 |
