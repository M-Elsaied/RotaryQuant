"""KV rotation ablation in PyTorch, for machines without MLX.

Scores the last ``--score-tokens`` tokens of non-overlapping WikiText-103 test
windows with the KV cache of every layer from ``--skip-layers`` on replaced by
its quantize/dequantize round trip. Uses the rotations of ``_rotations.py`` and
the repository codebooks. With the ``fp16`` policy the prefix is processed once on
raw KV and shared by all configurations; the scored tokens then read quantized
prefix and scored KV. With ``quantized`` one causal pass over the window reads
quantized KV everywhere. Both match the procedure of ``_kv_scoring.py``.

    python scripts/rotation_ablation_torch.py --model Qwen/Qwen2.5-1.5B \\
        --data test.parquet --context 512 --windows 64 --output-json out.json

Results are written after every batch. ``--minutes`` stops the run early.
"""

import argparse
import json
import time
from pathlib import Path

import _rotations as rot
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

CODEBOOKS = Path(__file__).resolve().parents[1] / "mlx-lm/mlx_lm/models/turboquant_codebooks"
STATE = {"config": None, "stage": "full", "kv": {}, "skip": 2, "mse": [], "calls": 0}
_ROT, _CB = {}, {}


def rotation(kind, heads, d, seed, layer, device):
    key = (kind, heads, d, seed, layer)
    if key not in _ROT:
        _ROT[key] = torch.from_numpy(rot.build(kind, heads, d, seed, layer)).to(device)
    return _ROT[key]


def codebook(d, bits, name, device):
    key = (d, bits, name)
    if key not in _CB:
        if name == "gauss":
            c, b = rot.gaussian_codebook(d, bits)
        else:
            z = np.load(CODEBOOKS / f"dim_{d}_{bits}bit.npz")
            c, b = z["centroids"], z["boundaries"]
        _CB[key] = tuple(torch.from_numpy(a.astype(np.float32)).to(device) for a in (c, b))
    return _CB[key]


def affine(x, bits, group=64):
    """Group-wise affine quantization as in mx.quantize."""
    shape, n = x.shape, 2**bits - 1
    g = x.reshape(*shape[:-1], -1, group)
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    flip = lo.abs() > hi.abs()
    scale = ((hi - lo) / n).clamp_min(1e-7)
    scale = torch.where(flip, scale, -scale)
    edge = torch.where(flip, lo, hi)
    q0 = torch.round(edge / scale)
    scale = torch.where(q0 != 0, edge / torch.where(q0 != 0, q0, torch.ones_like(q0)), scale)
    bias = torch.where(q0 != 0, edge, torch.zeros_like(edge))
    scale, bias = scale.half().float(), bias.half().float()
    return (torch.round((g - bias) / scale).clamp(0, n) * scale + bias).reshape(shape)


def roundtrip(x, cfg, layer):
    """Quantize and dequantize x of shape (B, H, T, d)."""
    STATE["calls"] += 1
    y = x.float()
    if cfg["kind"] == "affine":
        out = affine(y, cfg["bits"])
    else:
        h, d = x.shape[1], x.shape[-1]
        c, b = codebook(d, cfg["bits"], cfg.get("codebook"), x.device)
        norm = y.norm(dim=-1, keepdim=True)
        u = y / norm.clamp_min(1e-8)
        r = None if cfg["kind"] == "none" else rotation(cfg["kind"], h, d, cfg.get("seed", 0), layer, x.device)
        if r is not None:
            u = u @ r.transpose(-1, -2)
        u = c[torch.bucketize(u.contiguous(), b)]
        if r is not None:
            u = u @ r
        out = u * norm.half().float()
    if STATE["stage"] == "tail":
        err = ((out - y) ** 2).sum(-1) / (y**2).sum(-1).clamp_min(1e-12)
        STATE["mse"].append(err.mean())
    return out.to(x.dtype)


def attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    def attend(q, k, v, start):
        n = query.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(n, 1), v.repeat_interleave(n, 1)
        if start == 0:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scaling)
        t = k.shape[2]
        mask = torch.ones(q.shape[2], t, dtype=torch.bool, device=q.device).tril(start)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scaling)

    cfg, layer = STATE["config"], module.layer_idx
    if STATE["stage"] == "prefix":
        STATE["kv"][layer] = (key, value)
    start = 0
    if STATE["stage"] == "tail":
        k0, v0 = STATE["kv"][layer]
        start = k0.shape[2]
        key, value = torch.cat([k0, key], 2), torch.cat([v0, value], 2)
    if cfg is not None and layer >= STATE["skip"]:
        key, value = roundtrip(key, cfg, layer), roundtrip(value, cfg, layer)
    return attend(query, key, value, start).transpose(1, 2).contiguous(), None


ALL_ATTENTION_FUNCTIONS["kv_ablation"] = attention


def run_prefix(model, ids, prefix):
    """Process the first ``prefix`` tokens on raw KV and keep every layer's KV."""
    STATE.update(config=None, stage="prefix", kv={})
    with torch.inference_mode():
        model.model(input_ids=ids[:, :prefix], use_cache=False)


@torch.inference_mode()
def nll(model, ids, prefix, cfg=None, policy="fp16"):
    """Mean NLL of the tokens after position ``prefix``, one value per window.

    ``fp16`` needs ``run_prefix`` on the same ``ids`` first.
    """
    STATE.update(config=cfg, stage="tail" if policy == "fp16" else "full", mse=[], calls=0)
    if policy == "fp16":
        pos = torch.arange(prefix, ids.shape[1] - 1, device=ids.device)[None]
        h = model.model(input_ids=ids[:, prefix:-1], position_ids=pos, use_cache=False).last_hidden_state
    else:
        h = model.model(input_ids=ids[:, :-1], use_cache=False).last_hidden_state[:, prefix:]
    out = [F.cross_entropy(model.lm_head(hw).float(), y) for hw, y in zip(h, ids[:, prefix + 1 :])]
    expected = 0 if cfg is None else 2 * (model.config.num_hidden_layers - STATE["skip"])
    if STATE["calls"] != expected:
        raise RuntimeError(f"{STATE['calls']} KV round trips, expected {expected}: attention hook not in use")
    mse = torch.stack(STATE["mse"]) if STATE["mse"] else None
    kv = [] if mse is None else [float(mse[0::2].mean()), float(mse[1::2].mean())]
    return torch.stack(out).tolist(), kv


def check_full_attention(config, context):
    """Stop if a layer would not attend to the whole window: the hook uses a causal mask."""
    kinds = set(getattr(config, "layer_types", None) or ["full_attention"])
    window = getattr(config, "sliding_window", None)
    if kinds == {"full_attention"} or (kinds <= {"full_attention", "sliding_attention"} and window and window >= context):
        return
    raise SystemExit(f"unsupported attention layers {sorted(kinds)} (window {window}) at context {context}")


def load_ids(tok, path):
    if str(path).endswith(".parquet"):
        import pyarrow.parquet as pq

        text = "".join(pq.read_table(path)["text"].to_pylist())
    else:
        text = Path(path).read_text(encoding="utf-8")
    return tok(text, add_special_tokens=False)["input_ids"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True, help="WikiText-103 raw test split (.parquet or .txt)")
    ap.add_argument("--context", type=int, default=512)
    ap.add_argument("--score-tokens", type=int, default=256)
    ap.add_argument("--windows", type=int, default=64)
    ap.add_argument("--first-window", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1, help="use every STRIDE-th window of the text")
    ap.add_argument("--batch", type=int, default=8, help="windows per forward pass")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--skip-layers", type=int, default=2)
    ap.add_argument("--policies", default="fp16,quantized")
    ap.add_argument("--dtype", default="float32", choices=("float16", "bfloat16", "float32"))
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=1e9)
    ap.add_argument("--output-json", required=True)
    args = ap.parse_args()

    dev = args.device or ("cuda" if torch.cuda.is_available() else "xpu" if torch.xpu.is_available() else "cpu")
    if args.threads:
        torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation="kv_ablation"
    ).to(dev).eval()
    c = model.config
    d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    check_full_attention(c, args.context)
    STATE["skip"] = args.skip_layers
    ids = load_ids(tok, args.data)
    prefix = args.context - args.score_tokens - 1
    grid = rot.configurations(args.seeds)
    res = {
        "schema": "rotation_ablation/1", "engine": f"torch {torch.__version__} {dev}", "model": args.model,
        "dtype": args.dtype, "dataset": "wikitext-103-raw-v1 test", "context": args.context,
        "prefix_tokens": prefix, "scored_tokens": args.score_tokens, "skip_layers": args.skip_layers,
        "head_dim": d, "kv_heads": c.num_key_value_heads, "layers": c.num_hidden_layers,
        "first_window": args.first_window, "stride": args.stride, "fp": [], "nll": {},
        "configs": {rot.label(g): {**g, "bits_per_value": rot.rate(g, d)} for g in grid}, "rel_mse": {},
    }
    Path(args.output_json).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    step = args.context * args.stride
    last = min(args.first_window + args.windows, (len(ids) - args.context) // step + 1)
    for w in range(args.first_window, last, args.batch):
        rows = [ids[i * step : i * step + args.context] for i in range(w, min(w + args.batch, last))]
        x = torch.tensor(rows, device=dev)
        row = {}
        run_prefix(model, x, prefix)
        fp, _ = nll(model, x, prefix)
        for policy in args.policies.split(","):
            for g in grid:
                v, mse = nll(model, x, prefix, g, policy)
                row[f"{policy}/{rot.label(g)}"] = v
                if policy == "fp16":
                    res["rel_mse"].setdefault(rot.label(g), []).append(mse)
        res["fp"].extend(fp)
        for k, v in row.items():
            res["nll"].setdefault(k, []).extend(v)
        res["seconds"] = round(time.time() - t0)
        Path(args.output_json).write_text(json.dumps(res, indent=1))
        gap = {k: round(sum(res["nll"][k]) / len(v) - sum(v) / len(v), 3) for v in [res["fp"]] for k in row}
        print(len(res["fp"]), "windows", res["seconds"], "s", {k: g for k, g in gap.items() if k.endswith((":3", "#42"))}, flush=True)
        if time.time() - t0 > args.minutes * 60:
            break


if __name__ == "__main__":
    main()
