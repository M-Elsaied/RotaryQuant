# KV rotation ablation

Question: with codebook, bit width, skip layers and cache policy held fixed, does the KV rotation matter, and does the SO(4) block rotation add anything to the Hadamard transform?

| name | rotation |
|---|---|
| `none` | identity |
| `wht` | fixed Walsh-Hadamard transform |
| `rwht` | Hadamard with a random +/-1 diagonal |
| `so4` | random SO(4) block per 4 coordinates |
| `conj` | as `so4` with one quaternion, `v -> q v conj(q)` |
| `wht_so4` | Hadamard, then SO(4) blocks (`IsoQuantKVCache` default) |
| `rwht_so4` | randomized Hadamard, then SO(4) blocks |
| `dense` | dense random orthogonal matrix (`TurboQuantKVCache`) |

`affine` is `mx.quantize` with groups of 64. `:gauss` uses the Lloyd-Max codebook for a Gaussian instead of the shipped one. Seeded rotations use 5 seeds (`so4` and `conj`: 2). Data: every `--stride`-th window of the WikiText-103 raw test split; the last 256 tokens of each window are scored. Prefix policies are those of `--prefix-kv` in `measure_kv_fidelity.py`.

- `scripts/rotation_ablation.py`: MLX, through the repository caches and kernels.
- `scripts/rotation_ablation_torch.py`: PyTorch, CPU or GPU, same rotations and codebooks. The `rotation-ablation` workflow runs it.
- `scripts/rotation_ablation_summary.py`: tables with bootstrap intervals and paired contrasts.

## Mac runs needed

Small models run in CI. These need an Apple Silicon machine with the memory listed.

| run | model | memory | disk |
|---|---|---|---|
| A | `mlx-community/Qwen3-30B-A3B-4bit`, context 512 | 32 GB | 17 GB |
| B | same, context 2048, `fp16` prefix only | 32 GB | |
| C (optional) | `mlx-community/Llama-3.3-70B-Instruct-4bit`, context 512, `fp16` prefix only | 64 GB | 40 GB |

Setup, from the repository root on this branch:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e mlx-lm -e . huggingface_hub pytest pytest-timeout
python scripts/get_wikitext.py wikitext103_test.txt
python -m pytest mlx-lm/tests/test_rotation_ablation.py mlx-lm/tests/test_kv_scoring.py -q
```

Timing check first. It scores two windows and prints the total elapsed seconds after each. The first includes the slower token-by-token check, so use the second minus the first as the time per window:

```bash
python scripts/rotation_ablation.py --model mlx-community/Qwen3-30B-A3B-4bit \
  --data wikitext103_test.txt --context 512 --stride 9 --windows 2 --fused-windows 1 \
  --output-json /tmp/check.json
```

The runs:

```bash
# A
python scripts/rotation_ablation.py --model mlx-community/Qwen3-30B-A3B-4bit \
  --data wikitext103_test.txt --context 512 --stride 9 --windows 32 --fused-windows 8 \
  --output-json results/rotation_ablation/mlx_qwen3-30b-a3b_512.json
# B
python scripts/rotation_ablation.py --model mlx-community/Qwen3-30B-A3B-4bit \
  --data wikitext103_test.txt --context 2048 --stride 4 --windows 16 --policies fp16 --fused-windows 4 \
  --output-json results/rotation_ablation/mlx_qwen3-30b-a3b_2048.json
# C
python scripts/rotation_ablation.py --model mlx-community/Llama-3.3-70B-Instruct-4bit \
  --data wikitext103_test.txt --context 512 --stride 9 --windows 16 --policies fp16 --seeds 3 \
  --output-json results/rotation_ablation/mlx_llama-3.3-70b_512.json
```

Results are written after every window, so a run can be stopped at any point and what is on disk is usable. To continue, use `--first-window N` and a new output file. Leave `TURBOQUANT_*` and `ISOQUANT_*` environment variables unset.

To report: commit the JSON files to this branch, or attach them to the PR, and paste

1. the output of `python scripts/rotation_ablation_summary.py results/rotation_ablation/mlx_*.json`,
2. the `fused check` lines. Judge the mean signed gap (token by token minus one call) over all checked windows, not one window: at 3 bits a single window can move by several hundredths with chunk size alone. The check covers the fused kernels only; the tables are scored in one call through the dense read path,
3. chip, memory and macOS version, and anything that failed.
