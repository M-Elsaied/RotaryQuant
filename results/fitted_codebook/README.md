# Fitted codebook data

Raw results of `scripts/fitted_codebook.py` at `3e786ab`, MLX 0.32.4 on Apple Silicon, 128 windows of 512 tokens and 32 windows of source code per model. `*_codebooks.json` holds the fitted values per layer. `g64` is a local 4-bit conversion with group size 64; the other two models use the original weights.

Setup: `docs/FITTED_CODEBOOK.md`. Tables: `python scripts/fitted_codebook_report.py results/fitted_codebook/*.json`.

The scoring time of Qwen3-4B includes about four hours in which the machine was asleep.
