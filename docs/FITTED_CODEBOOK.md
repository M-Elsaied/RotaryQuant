# Fitted codebooks

At 3 bits every rotated coordinate is rounded to one of 8 values, the codebook. For head_dim 128 the shipped codebook was fitted to keys of one model, Qwen2.5-1.5B. In `results/learned_rotation/` a codebook refitted to the model lowered the loss of the plain Hadamard transform by 22 % on Qwen3-30B-A3B and 30 % on Qwen3-1.7B. That was one rotation, one fit and an unplanned comparison. This experiment repeats it with a rule fixed in advance.

Before the rule was applied to any model below, a small PyTorch check on Qwen3-0.6B (8 windows, five rotations) gave an NLL increase of 1.23 with the shipped codebook, 1.23 with the Gaussian one and 0.84 with fitted ones. Qwen3-0.6B is not part of the decision.

## What is compared

Three codebooks at 3 bits, all with the same cache, windows and unquantized prefix:

| name | codebook |
|---|---|
| `wht:3` | shipped with the library |
| `wht:3:gauss` | Lloyd-Max codebook of a Gaussian, the same for every model |
| `wht:3:fit` | fitted per layer to recorded keys and values, 8 values per layer |

Each is scored with five rotations: the fixed Hadamard transform (`wht`) and four with random signs (`rwht`, seeds 42 to 45). A codebook is compared with another under the same rotation and on the same window. Fitting uses `scripts/data/wikitext103_validation_part.txt`, which shares no article with the test split; the five rotations use three disjoint parts of it.

Test windows are 128 windows of 512 tokens that `results/learned_rotation/` did not use (`--offset 2`). Qwen3-4B and SmolLM3-3B have not been used in any earlier run.

Secondary: 4 bits with the fixed transform, 32 windows of Python source at 3 bits (text of another kind than the fitting text), `mx.quantize`, and a token-by-token check through the fused kernels.

## Decision rule

Fixed before any full run. "Loss" is the NLL increase over the unquantized cache at 3 bits, averaged over the five rotations. Intervals are 95 % and resample windows and rotations.

One codebook against another, per model:

- **PASS**: it removes at least 10 % of the loss of the other, and the interval of the difference is above zero.
- **FAIL**: the interval shows that it removes less than 10 %.
- **INCONCLUSIVE**: anything else.

`fit` passes on a model only if it passes against both `wht:3` and `gauss`. It fails if it fails against either.

Overall, the first that applies:

1. **Use a codebook fitted per model** if `fit` passes on Qwen3-30B-A3B and on at least one other model, and is not reliably worse than the shipped codebook on any.
2. **Use the Gaussian codebook** if the same holds for `gauss` against the shipped codebook.
3. **Keep the shipped codebook.** INCONCLUSIVE counts as not shown.

Secondary results cannot change the decision. Settings are not changed and configurations are not added after a full run has started.

## Mac runs

Needs Apple Silicon with 32 GB or more for the 30B model. From the repository root on this branch:

```bash
pip install -e mlx-lm -e . huggingface_hub pytest pytest-timeout
python -m pytest tests/test_fitted_codebook_report.py -q
(cd mlx-lm && python -m pytest tests/test_fitted_codebook.py tests/test_kv_scoring.py -q)
```

Set the model folders as relative paths, because they are written to the results. Leave all `ISOQUANT_*` and `TURBOQUANT_*` variables unset.

```bash
export M30=<Qwen3-30B-A3B, 4-bit, group size 64, the folder used before>
export M4=<Qwen/Qwen3-4B, original weights>
export M3=<HuggingFaceTB/SmolLM3-3B, original weights>
```

Short check of all three models:

```bash
for m in "$M4" "$M3" "$M30"; do
  python scripts/fitted_codebook.py --model "$m" --data wikitext103_test.txt --windows 1 --code-windows 1 \
    --fused-windows 1 --fit-windows 1 --output-json "/tmp/check_$(basename "$m").json" || break
done
```

Full runs:

```bash
mkdir -p results/fitted_codebook
for m in "$M30" "$M4" "$M3"; do
  python scripts/fitted_codebook.py --model "$m" --data wikitext103_test.txt \
    --output-json "results/fitted_codebook/$(basename "$m").json" || break
done
python scripts/fitted_codebook_report.py results/fitted_codebook/*.json | tee results/fitted_codebook/report.md
```

Results are written after every window. To continue an interrupted run, repeat the same command.
