# Fitted SO(4) block results

Setup, configurations and decision rule: `docs/LEARNED_ROTATION.md`. Regenerate the tables with `python scripts/learned_rotation_report.py results/learned_rotation/*.json`.

**Decision at 3 bits: drop SO(4), use Hadamard only.** Qwen3-30B-A3B did not pass, and `fit4` beat both cheaper controls on no model.

- MLX 0.32.4 on Apple Silicon, 128 windows of 512 tokens. `g64` is a local 4-bit conversion with group size 64.
- `Qwen2.5-1.5B` ran at `c23229a`. The two Qwen3 models ran at `2a50e56`, a local commit that adds compressed-cache reads to `qwen3.py`. That commit was not pushed; the equivalent change is in this branch. `qwen3_moe.py` already had these reads.
- The unfitted configurations agree with the separate PyTorch runs in `results/rotation_ablation/`. For Qwen3-1.7B at 3 bits: `wht` 0.622 here and 0.602 there, `wht_so4` 0.741 and 0.752, `affine` 1.224 and 1.199 (128 and 64 windows).
- Intervals are not corrected for multiple comparisons. The 2-bit results and all comparisons outside the rule are exploratory.

## models/Qwen2.5-1.5B

128 windows of 512 tokens, last 256 scored, 26 compressed layers, head_dim 128, unquantized NLL 2.238, mlx 0.32.4, fitting 261 s, scoring 1930 s

| configuration | seeds | NLL increase | rounding error, fitting data | rounding error, held-out |
|---|---|---|---|---|
| fit_full:3 | 1 | +0.0760 [+0.0691, +0.0827] | 0.0272 | 0.0308 |
| fit2:3 | 1 | +0.0846 [+0.0779, +0.0914] | 0.0321 | 0.0323 |
| fit8:3 | 1 | +0.0868 [+0.0809, +0.0927] | 0.0306 | 0.0315 |
| wht:3:fit | 1 | +0.0883 [+0.0817, +0.0947] | 0.0329 | 0.0330 |
| wht:3 | 1 | +0.0892 [+0.0826, +0.0956] | 0.0330 | 0.0330 |
| fit4:3 | 3 | +0.0921 [+0.0818, +0.1017] | 0.0313 | 0.0318 |
| wht_so4:3 | 3 | +0.0990 [+0.0904, +0.1074] | 0.0336 | 0.0336 |
| affine:3 | 1 | +0.2111 [+0.2000, +0.2229] | - | - |
| fit_full:2 | 1 | +0.2724 [+0.2588, +0.2860] | 0.0858 | 0.0983 |
| fit4:2 | 3 | +0.3614 [+0.3464, +0.3761] | 0.1050 | 0.1067 |
| fit2:2 | 1 | +0.3651 [+0.3497, +0.3804] | 0.1089 | 0.1096 |
| fit8:2 | 1 | +0.3727 [+0.3598, +0.3859] | 0.1016 | 0.1049 |
| wht:2 | 1 | +0.4005 [+0.3843, +0.4172] | 0.1130 | 0.1131 |
| wht:2:fit | 1 | +0.4154 [+0.3986, +0.4330] | 0.1129 | 0.1130 |
| wht_so4:2 | 3 | +0.4248 [+0.3975, +0.4577] | 0.1147 | 0.1148 |
| affine:2 | 1 | +1.6252 [+1.5813, +1.6701] | - | - |

**3 bits: FAIL.** Loss removed by fitting SO(4) after Hadamard: -0.0029 [-0.0127, +0.0073], -3% of the Hadamard loss (needed: 10%).

- wht:3:fit minus fit4:3: -0.0038 [-0.0134, +0.0066], fit4 not reliably better
- fit2:3 minus fit4:3: -0.0076 [-0.0175, +0.0025], fit4 not reliably better

**2 bits: INCONCLUSIVE.** Loss removed by fitting SO(4) after Hadamard: +0.0391 [+0.0263, +0.0519], 10% of the Hadamard loss (needed: 10%).

- wht:2:fit minus fit4:2: +0.0539 [+0.0403, +0.0676], fit4 better
- fit2:2 minus fit4:2: +0.0037 [-0.0081, +0.0157], fit4 not reliably better

## models/Qwen3-1.7B

128 windows of 512 tokens, last 256 scored, 26 compressed layers, head_dim 128, unquantized NLL 2.799, mlx 0.32.4, fitting 1030 s, scoring 4237 s

| configuration | seeds | NLL increase | rounding error, fitting data | rounding error, held-out |
|---|---|---|---|---|
| fit_full:3 | 1 | +0.4302 [+0.4049, +0.4562] | 0.0270 | 0.0303 |
| wht:3:fit | 1 | +0.4380 [+0.4121, +0.4641] | 0.0317 | 0.0318 |
| fit8:3 | 1 | +0.5070 [+0.4749, +0.5420] | 0.0301 | 0.0310 |
| fit4:3 | 3 | +0.5265 [+0.4885, +0.5646] | 0.0308 | 0.0312 |
| fit2:3 | 1 | +0.5678 [+0.5322, +0.6039] | 0.0315 | 0.0317 |
| wht:3 | 1 | +0.6221 [+0.5898, +0.6541] | 0.0323 | 0.0323 |
| wht_so4:3 | 3 | +0.7410 [+0.6828, +0.8057] | 0.0328 | 0.0328 |
| affine:3 | 1 | +1.2242 [+1.1822, +1.2675] | - | - |
| fit_full:2 | 1 | +1.0154 [+0.9762, +1.0530] | 0.0811 | 0.0921 |
| fit8:2 | 1 | +2.0592 [+1.9845, +2.1343] | 0.0964 | 0.0992 |
| fit2:2 | 1 | +2.2230 [+2.1477, +2.3001] | 0.1042 | 0.1048 |
| wht:2:fit | 1 | +2.2421 [+2.1735, +2.3145] | 0.1074 | 0.1074 |
| affine:2 | 1 | +2.4564 [+2.3941, +2.5223] | - | - |
| fit4:2 | 3 | +2.4793 [+2.2687, +2.7592] | 0.1000 | 0.1014 |
| wht_so4:2 | 3 | +2.5260 [+2.3426, +2.7656] | 0.1111 | 0.1111 |
| wht:2 | 1 | +2.6923 [+2.6173, +2.7663] | 0.1099 | 0.1100 |

**3 bits: PASS.** Loss removed by fitting SO(4) after Hadamard: +0.0956 [+0.0559, +0.1365], 15% of the Hadamard loss (needed: 10%).

- wht:3:fit minus fit4:3: -0.0886 [-0.1234, -0.0501], fit4 not reliably better
- fit2:3 minus fit4:3: +0.0412 [-0.0018, +0.0846], fit4 not reliably better

**2 bits: INCONCLUSIVE.** Loss removed by fitting SO(4) after Hadamard: +0.2130 [-0.0704, +0.4178], 8% of the Hadamard loss (needed: 10%).

- wht:2:fit minus fit4:2: -0.2372 [-0.5130, -0.0324], fit4 not reliably better
- fit2:2 minus fit4:2: -0.2564 [-0.5336, -0.0479], fit4 not reliably better

## models/Qwen3-30B-A3B-g64

128 windows of 512 tokens, last 256 scored, 46 compressed layers, head_dim 128, unquantized NLL 2.193, mlx 0.32.4, fitting 509 s, scoring 4270 s

| configuration | seeds | NLL increase | rounding error, fitting data | rounding error, held-out |
|---|---|---|---|---|
| wht:3:fit | 1 | +0.0979 [+0.0883, +0.1075] | 0.0323 | 0.0323 |
| fit_full:3 | 1 | +0.1035 [+0.0944, +0.1128] | 0.0274 | 0.0309 |
| fit4:3 | 3 | +0.1222 [+0.1107, +0.1345] | 0.0312 | 0.0317 |
| wht:3 | 1 | +0.1255 [+0.1122, +0.1390] | 0.0326 | 0.0326 |
| fit2:3 | 1 | +0.1275 [+0.1148, +0.1406] | 0.0318 | 0.0321 |
| fit8:3 | 1 | +0.1357 [+0.1241, +0.1480] | 0.0306 | 0.0315 |
| wht_so4:3 | 3 | +0.1416 [+0.1236, +0.1578] | 0.0331 | 0.0331 |
| affine:3 | 1 | +0.2379 [+0.2236, +0.2525] | - | - |
| fit_full:2 | 1 | +0.4382 [+0.4142, +0.4627] | 0.0863 | 0.0981 |
| fit8:2 | 1 | +0.6365 [+0.6049, +0.6699] | 0.1008 | 0.1038 |
| fit4:2 | 3 | +0.7412 [+0.7001, +0.7865] | 0.1037 | 0.1054 |
| fit2:2 | 1 | +0.8099 [+0.7780, +0.8421] | 0.1070 | 0.1077 |
| wht:2:fit | 1 | +0.8968 [+0.8585, +0.9361] | 0.1094 | 0.1094 |
| wht_so4:2 | 3 | +0.9004 [+0.8296, +0.9745] | 0.1128 | 0.1129 |
| wht:2 | 1 | +1.0071 [+0.9722, +1.0431] | 0.1105 | 0.1105 |
| affine:2 | 1 | +2.5235 [+2.4671, +2.5816] | - | - |

**3 bits: INCONCLUSIVE.** Loss removed by fitting SO(4) after Hadamard: +0.0033 [-0.0092, +0.0155], 3% of the Hadamard loss (needed: 10%).

- wht:3:fit minus fit4:3: -0.0242 [-0.0364, -0.0127], fit4 not reliably better
- fit2:3 minus fit4:3: +0.0054 [-0.0069, +0.0172], fit4 not reliably better

**2 bits: PASS.** Loss removed by fitting SO(4) after Hadamard: +0.2658 [+0.2276, +0.3023], 26% of the Hadamard loss (needed: 10%).

- wht:2:fit minus fit4:2: +0.1555 [+0.1171, +0.1913], fit4 better
- fit2:2 minus fit4:2: +0.0687 [+0.0293, +0.1055], fit4 better

## Decision inputs

| bits | model | against Hadamard | beats both cheaper controls |
|---|---|---|---|
| 3 | models/Qwen2.5-1.5B | FAIL | no |
| 3 | models/Qwen3-1.7B | PASS | no |
| 3 | models/Qwen3-30B-A3B-g64 | INCONCLUSIVE | no |
| 2 | models/Qwen2.5-1.5B | INCONCLUSIVE | no |
| 2 | models/Qwen3-1.7B | INCONCLUSIVE | no |
| 2 | models/Qwen3-30B-A3B-g64 | PASS | yes |
