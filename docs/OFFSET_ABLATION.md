# Key offset and rotation

The keys of one head share an offset: their mean before the rotary embedding. It holds about 70 % of the key energy in the small models tried so far. A rotation spreads it over all coordinates but leaves its size unchanged, so a 3-bit code spends most of its range on it. [PRO-KV](https://arxiv.org/abs/2612.19709) removes it: the mean of the prompt keys is taken once, turned to the position of each key, subtracted before rounding and added back after. This experiment asks how much that helps here, and which rotation is still needed afterwards.

Before the rule was fixed, a PyTorch check on three models that are not part of the decision (one rotation, Gaussian codebook, 8 to 16 windows) gave these NLL increases at 3 bits:

| model | Hadamard | offset removed | Hadamard + SO(4), offset removed | MLX affine, offset removed |
|---|---|---|---|---|
| Qwen3-0.6B | 1.278 | 0.257 | 0.293 | 0.375 |
| Qwen2.5-0.5B | 0.465 | 0.097 | 0.133 | 0.287 |
| SmolLM2-135M | 0.163 | 0.071 | 0.096 | 0.184 |

## What is compared

Every configuration is scored with the offset kept and with it removed, on the same windows and the same unquantized prefix (255 tokens). Only keys are shifted.

| name | rotation at 3 bits | draws |
|---|---|---|
| `wht` | Hadamard transform; draw 0 fixed, draws 1 to 4 with random signs | 5 |
| `wht_so4` | the same matrix as `wht` in that draw, then random SO(4) blocks | 5 |
| `dense` | random orthogonal matrix | 5 |
| `affine` | `mx.quantize`, group size 64, no rotation | 1 |
| `none` | no rotation | 1 |

Rotated configurations use the Gaussian codebook, which is not fitted to any model, and are rounded as in `IsoQuantKVCache`. The first two layers stay unquantized. The scored tokens read a cache of rounded keys and values, not the fused kernels, which do not support the shift yet.

Storage differs slightly: at head_dim 128 the rotated caches use 3 bits plus one fp16 norm per vector (3.125 bits per value) and `affine` 3 bits plus a scale and bias per 64 values (3.5). The offset adds one vector per head and layer.

Models: Qwen3-30B-A3B, Qwen3-4B, SmolLM3-3B, Llama-3.1-8B-Instruct. Windows: 128 of 512 tokens, not used in `results/learned_rotation/` or `results/fitted_codebook/`.

Secondary: 16 windows of 4096 tokens, the shipped codebook, and 2 and 4 bits.

## Decision rule

Fixed before any full run. "Loss" is the NLL increase over the unquantized cache at 3 bits, averaged over the draws. Intervals are 95 % and resample windows and draws. One configuration against another, per model:

- **PASS**: it removes at least 10 % of the loss of the other, and the interval of the difference is above zero.
- **FAIL**: the interval shows that it removes less than 10 %.
- **INCONCLUSIVE**: anything else.

A change is adopted if it passes on Qwen3-30B-A3B and on at least two other models, and is not reliably worse on any.

1. **Remove the offset**: `wht` removed against `wht` kept. If this is not adopted, the plain Hadamard cache stays and the other questions do not count.
2. **Add SO(4) blocks**: `wht_so4` against `wht`, both removed.
3. **Use a dense rotation**: `dense` against `wht`, both removed.
4. **Keep the Hadamard transform**: `wht` against `affine`, both removed. If this is not adopted, a rotation is not shown to be needed once the offset is gone.

Secondary results cannot change the decisions. Settings are not changed and configurations are not added after a full run has started.

## Mac runs

Needs Apple Silicon with 32 GB or more for the 30B model. From the repository root on this branch:

```bash
pip install -e mlx-lm -e . huggingface_hub pytest pytest-timeout
python scripts/get_wikitext.py wikitext103_test.txt
python -m pytest tests/test_offset_ablation_report.py -q
(cd mlx-lm && python -m pytest tests/test_offset_ablation.py -q)
```

Set the model folders as relative paths, because they are written to the results. The report finds the 30B model by `30B` in its folder name.

```bash
export M30=<Qwen3-30B-A3B, 4-bit, group size 64, the folder used before>
export M4=<Qwen/Qwen3-4B, the folder used before>
export M3=<HuggingFaceTB/SmolLM3-3B, the folder used before>
export M8=<mlx-community/Meta-Llama-3.1-8B-Instruct-4bit, new download, about 4.5 GB; other copies lack the rope scaling>
```

Short check of all four models:

```bash
for m in "$M4" "$M3" "$M8" "$M30"; do
  python scripts/offset_ablation.py --model "$m" --data wikitext103_test.txt --windows 1 --long-windows 1 \
    --output-json "/tmp/check_$(basename "$m").json" || break
done
```

Full runs:

```bash
mkdir -p results/offset_ablation
for m in "$M30" "$M4" "$M3" "$M8"; do
  caffeinate -i python scripts/offset_ablation.py --model "$m" --data wikitext103_test.txt \
    --output-json "results/offset_ablation/$(basename "$m").json" || break
done
python scripts/offset_ablation_report.py results/offset_ablation/*.json | tee results/offset_ablation/report.md
```

Results are written after every window. To continue an interrupted run, repeat the same command.
