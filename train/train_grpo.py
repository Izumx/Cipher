"""GRPO (RLVR) on agentic decision points, GLM-style.

Reward is programmatic (train/verifier.check_expect): did the model emit exactly
one well-formed tool call with the right tool and arguments. No new knowledge вЂ”
this only sharpens tool choice and, above all, "keep probing after a
tool_response".

Data: data/rlvr_tasks.jsonl (built by data/build_rlvr.py). Start from the v2.x
adapter so the policy keeps the agentic/uncensored behaviour.

Usage (pilot):
  python train/train_grpo.py --resume adapters\\cipher-v2-1-init --limit 60 --max-steps 3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj",
           "down_proj"]

import sys  # noqa: E402
sys.path.insert(0, str(ROOT / "train"))
from verifier import check_expect  # noqa: E402


def build_dataset(path, limit=0):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    if limit:
        rows = rows[:limit]
    data = [{"prompt": r["prompt_messages"], "expect": r["expect"]} for r in rows]
    return Dataset.from_list(data)


def _as_text(completion):
    """trl may pass a conversational completion (list of messages) or a string."""
    if isinstance(completion, str):
        return completion
    if isinstance(completion, list) and completion:
        for m in reversed(completion):
            if isinstance(m, dict) and m.get("role") == "assistant":
                return m.get("content") or ""
        last = completion[-1]
        return last.get("content", "") if isinstance(last, dict) else str(last)
    return str(completion)


def make_reward():
    def reward(completions, expect=None, **kwargs):
        expect = expect or [{} for _ in completions]
        out = []
        for completion, exp in zip(completions, expect):
            ok, _ = check_expect(_as_text(completion), exp)
            out.append(1.0 if ok else 0.0)
        return out
    return reward


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "v6-fp16"))
    ap.add_argument("--data", default=str(ROOT / "data" / "rlvr_tasks.jsonl"))
    ap.add_argument("--out", default=str(ROOT / "adapters" / "cipher-grpo"))
    ap.add_argument("--resume", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--max-completion", type=int, default=160)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--save-steps", type=int, default=20)
    ap.add_argument("--logging-steps", type=int, default=1)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    args = ap.parse_args()

    from trl import GRPOConfig, GRPOTrainer

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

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
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.resume, is_trainable=True)
        peft_config = None
        print("resumed adapter", args.resume)

    cfg = GRPOConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_generations=args.num_generations,
        max_completion_length=args.max_completion,
        temperature=args.temperature,
        beta=0.0,
        bf16=True,
        gradient_checkpointing=True,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        report_to=[],
        save_only_model=True,
    )
    ds = build_dataset(args.data, args.limit)
    print("train rows", len(ds))
    trainer = GRPOTrainer(
        model=model, reward_funcs=make_reward(), args=cfg,
        train_dataset=ds, processing_class=tok, peft_config=peft_config)
    trainer.train()
    trainer.save_model(args.out)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
