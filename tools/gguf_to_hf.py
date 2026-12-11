"""Convert an F16 GGUF (qwen35 arch, e.g. dequantized IzumxAI-9B-v6) back to HF safetensors.

Inverse of llama.cpp's conversion/qwen.py for Qwen3.5 text models:
  * zero-centered RMSNorm weights are stored as hf+1 in GGUF (except linear_attn.norm)
  * linear_attn.A_log is stored as -exp(A_log)
  * linear_attn.dt_bias is stored raw
  * V heads of linear attention are reordered grouped -> tiled
  * conv1d is stored squeezed as [channels, kernel]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file
from gguf import GGUFReader, GGMLQuantizationType, quants

# --- geometry of Qwen3.5-9B text model (must match config) -------------------
NUM_K_HEADS = 16
NUM_V_HEADS = 32
HEAD_K_DIM = 128
HEAD_V_DIM = 128
NUM_V_PER_K = NUM_V_HEADS // NUM_K_HEADS
QKV_V_OFFSET = HEAD_K_DIM * NUM_K_HEADS * 2  # q + k channels


def reorder_v_heads(t: torch.Tensor, dim: int, head_dim: int) -> torch.Tensor:
    """Inverse of llama.cpp's grouped -> tiled V-head permutation."""
    shape = list(t.shape)
    if dim < 0:
        dim += len(shape)
    new_shape = shape[:dim] + [NUM_V_PER_K, NUM_K_HEADS, head_dim] + shape[dim + 1:]
    t = t.reshape(*new_shape)
    perm = list(range(len(new_shape)))
    perm[dim], perm[dim + 1] = perm[dim + 1], perm[dim]
    return t.permute(*perm).contiguous().reshape(*shape)


def hf_name(gguf_name: str) -> tuple[str, str]:
    """Return (hf_key, transform)."""
    if gguf_name == "token_embd.weight":
        return "model.embed_tokens.weight", "T"
    if gguf_name == "output.weight":
        return "lm_head.weight", "T"
    if gguf_name == "output_norm.weight":
        return "model.norm.weight", "NORM"

    _, idx, rest = gguf_name.split(".", 2)
    base = f"model.layers.{idx}"
    table = {
        "attn_norm.weight": (f"{base}.input_layernorm.weight", "NORM"),
        "post_attention_norm.weight": (f"{base}.post_attention_layernorm.weight", "NORM"),
        "ffn_gate.weight": (f"{base}.mlp.gate_proj.weight", "T"),
        "ffn_up.weight": (f"{base}.mlp.up_proj.weight", "T"),
        "ffn_down.weight": (f"{base}.mlp.down_proj.weight", "T"),
        # full attention
        "attn_q.weight": (f"{base}.self_attn.q_proj.weight", "T"),
        "attn_k.weight": (f"{base}.self_attn.k_proj.weight", "T"),
        "attn_v.weight": (f"{base}.self_attn.v_proj.weight", "T"),
        "attn_output.weight": (f"{base}.self_attn.o_proj.weight", "T"),
        "attn_q_norm.weight": (f"{base}.self_attn.q_norm.weight", "NORM"),
        "attn_k_norm.weight": (f"{base}.self_attn.k_norm.weight", "NORM"),
        # linear attention
        "attn_qkv.weight": (f"{base}.linear_attn.in_proj_qkv.weight", "TQKV"),
        "attn_gate.weight": (f"{base}.linear_attn.in_proj_z.weight", "TZ"),
        "ssm_alpha.weight": (f"{base}.linear_attn.in_proj_a.weight", "TBA"),
        "ssm_beta.weight": (f"{base}.linear_attn.in_proj_b.weight", "TBA"),
        "ssm_a": (f"{base}.linear_attn.A_log", "ALOG"),
        "ssm_dt.bias": (f"{base}.linear_attn.dt_bias", "DTB"),
        "ssm_norm.weight": (f"{base}.linear_attn.norm.weight", "I"),
        "ssm_out.weight": (f"{base}.linear_attn.out_proj.weight", "TOUT"),
        "ssm_conv1d.weight": (f"{base}.linear_attn.conv1d.weight", "CONV"),
    }
    if rest not in table:
        raise KeyError(gguf_name)
    return table[rest]


def transform(arr: np.ndarray, kind: str) -> torch.Tensor:
    # gguf-py already returns arrays with dimensions reversed (HF layout [out, in]).
    t = torch.from_numpy(np.array(arr, copy=True))
    if kind in ("T", "I"):
        return t.contiguous()
    if kind == "NORM":  # HF is zero-centered: hf = gguf - 1
        return (t - 1.0).contiguous()
    if kind == "TQKV":  # [8192, 4096]: q | k | v, reorder only V rows
        qk, v = t[:QKV_V_OFFSET], t[QKV_V_OFFSET:]
        return torch.cat([qk, reorder_v_heads(v, 0, HEAD_V_DIM)], dim=0)
    if kind == "TZ":
        return reorder_v_heads(t, 0, HEAD_V_DIM)
    if kind == "TBA":
        return reorder_v_heads(t, 0, 1)
    if kind == "DTB":
        return reorder_v_heads(t.reshape(-1), 0, 1)
    if kind == "ALOG":  # gguf stores -exp(A_log)
        v = reorder_v_heads(t.reshape(-1), 0, 1)
        return torch.log(torch.clamp(-v, min=1e-8))
    if kind == "TOUT":
        return reorder_v_heads(t, 1, HEAD_V_DIM)
    if kind == "CONV":  # [channels, kernel] -> [channels, 1, kernel]
        qk, v = t[:QKV_V_OFFSET], t[QKV_V_OFFSET:]
        c = torch.cat([qk, reorder_v_heads(v, 0, HEAD_V_DIM)], dim=0)
        return c.unsqueeze(1).contiguous()
    raise ValueError(kind)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-config", default=str(Path(__file__).resolve().parents[1] / "models" / "base-qwen35" / "config.json"))
    ap.add_argument("--max-shard-gb", type=float, default=4.0)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    reader = GGUFReader(args.gguf, "r")
    print(f"gguf tensors: {len(reader.tensors)}")

    shard, shard_bytes, shard_idx, total = {}, 0, 1, 0
    limit = args.max_shard_gb * (1 << 30)

    def flush():
        nonlocal shard, shard_bytes, shard_idx
        if not shard:
            return
        name = f"model-{shard_idx:05d}.safetensors"
        save_file(shard, str(out / name), metadata={"format": "pt"})
        print(f"wrote {name} ({shard_bytes / 1e9:.2f} GB)")
        shard, shard_bytes = {}, 0
        shard_idx += 1

    for tensor in reader.tensors:
        key, kind = hf_name(tensor.name)
        arr = tensor.data
        if tensor.tensor_type not in (GGMLQuantizationType.F32, GGMLQuantizationType.F16,
                                      GGMLQuantizationType.BF16):
            arr = quants.dequantize(arr, tensor.tensor_type)
        w = transform(arr, kind)
        if w.dtype == torch.float32 and w.ndim > 1:
            w = w.half()  # keep 9B of weights compact; 1D params stay fp32
        if not torch.isfinite(w.float()).all():
            raise ValueError(f"non-finite values in {tensor.name}")
        shard[key] = w
        total += w.numel() * w.element_size()
        shard_bytes += w.numel() * w.element_size()
        if shard_bytes >= limit:
            flush()
    flush()

    cfg = json.loads(Path(args.base_config).read_text())
    tcfg = dict(cfg["text_config"])
    tcfg.pop("dtype", None)
    tcfg["model_type"] = "qwen3_5_text"
    tcfg["architectures"] = ["Qwen3_5ForCausalLM"]
    (out / "config.json").write_text(json.dumps(tcfg, indent=2))
    print(f"total weights: {total / 1e9:.2f} GB in {shard_idx - 1} shards")


if __name__ == "__main__":
    main()
