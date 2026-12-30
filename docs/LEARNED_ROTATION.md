# Fitted SO(4) blocks

`IsoQuantKVCache` applies a Walsh-Hadamard transform and then random SO(4) blocks. The ablation in `docs/ROTATION_ABLATION.md` found no reliable gain from the random blocks at 3 bits. This experiment asks whether blocks **fitted to the model** help.

## What is compared

All configurations use the same cache, the same windows and an unquantized prefix, at 3 and at 2 bits.

| name | rotation | fitted values |
|---|---|---|
| `wht` | Hadamard only (the baseline) | none |
| `fit4` | Hadamard, then fitted SO(4) blocks, 3 separate fits | 6 per block of 4 |
| `wht:fit` | Hadamard only, with a fitted codebook per layer | 8 or 4 per layer |
| `fit2` | Hadamard, then fitted rotations of 2 coordinates | 1 per block of 2 |
| `fit8`, `fit_full` | Hadamard, then fitted blocks of 8, or one full rotation | 28 per block of 8, or d(d-1)/2 |
| `wht_so4` | Hadamard, then random SO(4) blocks, 3 seeds | none |
| `affine` | `mx.quantize`, groups of 64 | none |

`wht:fit` and `fit2` are cheaper than `fit4`. `fit8` and `fit_full` show how much a larger rotation could gain and do not enter the decision.

Fitting uses keys and values recorded from `scripts/data/wikitext103_validation_part.txt`, the first articles of the WikiText-103 raw validation split (from Wikipedia, CC BY-SA). No article is shared with the test split used for scoring. Blocks start at the identity, so fitting starts from `wht`.

## Decision rule

Fixed before any full run. It applies to 3 bits, at 128 windows of 512 tokens per model. "Loss" is the NLL increase over the unquantized cache.

Per model, against `wht`:

- **PASS**: `fit4` removes at least 10 % of the `wht` loss, and the 95 % interval of the difference is above zero.
- **FAIL**: the 95 % interval shows that `fit4` removes less than 10 % of the `wht` loss.
- **INCONCLUSIVE**: anything else.

Overall:

- **Keep SO(4)** if Qwen3-30B-A3B and at least one of the two small models PASS, and on those models `fit4` is also reliably better than both `wht:fit` and `fit2`.
- **Otherwise drop SO(4)** and use Hadamard only. INCONCLUSIVE counts as not shown.

The same table is reported for 2 bits. It is a secondary result and cannot change the 3-bit decision. Settings are not changed and configurations are not added after a full run has started.

## Result

SO(4) is dropped at 3 bits. `fit4` against `wht`: FAIL on Qwen2.5-1.5B (-3 % of the loss removed), PASS on Qwen3-1.7B (15 %), INCONCLUSIVE on Qwen3-30B-A3B (3 %). It was not reliably better than both cheaper controls on any model. Tables and raw data: `results/learned_rotation/`.

## Mac runs

Needs Apple Silicon with 32 GB or more for the 30B model.

Setup, from the repository root on this branch:

```bash
pip install -e mlx-lm -e . huggingface_hub pytest pytest-timeout
python -m pytest tests/test_learned_rotation_report.py -q
(cd mlx-lm && python -m pytest tests/test_learned_rotation.py -q)
```

Set the three model folders (relative paths, they are written to the results) and leave all `ISOQUANT_*` and `TURBOQUANT_*` variables unset:

```bash
export M30=<Qwen3-30B-A3B, 4-bit, group size 64>
export M15=<Qwen/Qwen2.5-1.5B, original weights>
export M17=<Qwen/Qwen3-1.7B, original weights>
mkdir -p results/learned_rotation
```

Short check:

```bash
python scripts/learned_rotation.py --model "$M15" --data wikitext103_test.txt \
  --windows 2 --fit-windows 4 --fit-steps 60 --output-json /tmp/check.json
```

Full runs:

```bash
for m in "15:$M15" "17:$M17" "30:$M30"; do
  python scripts/learned_rotation.py --model "${m#*:}" --data wikitext103_test.txt \
    --output-json results/learned_rotation/m${m%%:*}.json 2>&1 | tee results/learned_rotation/m${m%%:*}.log
done
python scripts/learned_rotation_report.py results/learned_rotation/m*.json | tee results/learned_rotation/report.md
```

Results are written after every window. To finish an interrupted run, start that model again from the beginning, because the fits belong to one run.
