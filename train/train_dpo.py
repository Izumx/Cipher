"""DPO on tool-choice / continuation preference pairs (optional Stage 2).

Pairs come from train/rft.py: chosen = a completion that passed the verifier,
rejected = one that failed on the same prompt. Reference model is the frozen
base (adapter disabled), so no second copy is resident.

Usage:
  python train/train_dpo.py --resume adapters\\cipher-v2-1-init --limit 60 --max-steps 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
           "down_proj"]


def build_dataset(path, limit=0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if limit:
        rows = rows[:limit]
    data = []
    for r in rows:
        data.append({
            "prompt": r["messages"],
            "chosen": [{"role": "assistant", "content": r["chosen"]}],
            "rejected": [{"role": "assistant", "content": r["rejected"]}],
        })
    return Dataset.from_list(data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "v6-fp16"))
    ap.add_argument("--data", default=str(ROOT / "data" / "rft_pairs.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "adapters" / "cipher-dpo"))
    ap.add_argument("--resume", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--max-length", type=int, default=1024)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-steps", type=int, default=20)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    args = ap.parse_args()

    from trl import DPOConfig, DPOTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_quant_storage=torch.bfloat16)
    model = Qwen3_5ForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, dtype=torch.bfloat16,
        device_map={"": 0}, attn_implementation="sdpa")
    model.config.use_cache = False

    peft_config = LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM", target_modules=TARGETS)
    if args.resume:
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
        peft_config = None
        print("resumed adapter", args.resume)

    cfg = DPOConfig(
        output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.lr, per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum, beta=args.beta,
        max_length=args.max_length, bf16=True, gradient_checkpointing=True,
        logging_steps=1, save_steps=args.save_steps, report_to=[],
        save_only_model=True)
    ds = build_dataset(args.data, args.limit)
    print("train pairs", len(ds))
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds,
                         processing_class=tok, peft_config=peft_config)
    trainer.train()
    trainer.save_model(args.out)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
