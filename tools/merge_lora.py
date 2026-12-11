"""Merge a Cipher LoRA adapter into fp16 base weights (CPU, bf16)."""
import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(Path(__file__).resolve().parents[1] / "models" / "v6-fp16"))
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    args = ap.parse_args()

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16
    print("loading base on CPU...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base, dtype=dtype, device_map="cpu", low_cpu_mem_usage=True,
        attn_implementation="sdpa")
    print("applying adapter", args.adapter)
    model = PeftModel.from_pretrained(model, args.adapter, device_map="cpu")
    model = model.merge_and_unload()
    model.eval()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True, max_shard_size="4GB")
    AutoTokenizer.from_pretrained(args.base).save_pretrained(out)
    print("merged ->", out)


if __name__ == "__main__":
    main()
