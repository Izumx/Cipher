"""Cipher-9B QLoRA trainer (portable: Windows / Linux / Colab / Kaggle).

Data format: JSONL, one object per line:
    {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}], "source": "..."}

Loss is computed on assistant tokens only; examples are packed into fixed-size bins.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import torch

# Avoid HF kernel-hub lookups (rate limits, and we already have triton + fla installed).
os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import BitsAndBytesConfig, Qwen3_5Config, Qwen3_5ForCausalLM

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj",
           "in_proj_qkv", "in_proj_z", "out_proj",
           "gate_proj", "up_proj", "down_proj"]


def pick_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp16":
        return torch.float16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_jsonl(path: str):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def render(tok, messages, add_generation_prompt):
    fixed = []
    for m in messages:
        if m["role"] == "tool":
            fixed.append({"role": "user",
                          "content": f"<tool_response>\n{m['content']}\n</tool_response>"})
        else:
            fixed.append({"role": m["role"], "content": m["content"]})
    return tok.apply_chat_template(fixed, tokenize=False,
                                   add_generation_prompt=add_generation_prompt)


def encode_example(tok, messages, max_len):
    """(input_ids, labels): supervise every assistant turn (incl. tool calls), mask the rest."""
    ids = tok(render(tok, messages, False), add_special_tokens=False).input_ids
    labels = [-100] * len(ids)
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        pre = tok(render(tok, messages[:i], True), add_special_tokens=False).input_ids
        upto = tok(render(tok, messages[:i + 1], False), add_special_tokens=False).input_ids
        a, b = len(pre), len(upto)
        if a >= b or ids[:b] != upto:
            continue
        labels[a:b] = ids[a:b]
    if len(ids) > max_len:
        ids, labels = ids[:max_len], labels[:max_len]
    return ids, labels


def build_bins(rows, tok, seq_len, skip_overlong=True):
    """Pack examples into fixed-length bins: list of (input_ids, labels)."""
    bins, cur_ids, cur_lab = [], [], []

    def flush():
        nonlocal cur_ids, cur_lab
        if not cur_ids:
            return
        pad = seq_len - len(cur_ids)
        ids = cur_ids + [tok.pad_token_id or tok.eos_token_id] * pad
        lab = cur_lab + [-100] * pad
        bins.append((ids, lab))
        cur_ids, cur_lab = [], []

    for r in rows:
        ids, lab = encode_example(tok, r["messages"], seq_len)
        if not any(x != -100 for x in lab):
            continue
        if skip_overlong and len(ids) >= seq_len:
            # keep truncated overlong examples only if they still carry supervision
            if not any(x != -100 for x in lab[-32:]):
                continue
        for i, (a, b) in enumerate(zip(ids, lab)):
            cur_ids.append(a)
            cur_lab.append(b)
            if len(cur_ids) == seq_len:
                flush()
        # separator between examples
        if len(cur_ids) < seq_len - 1:
            cur_ids.append(tok.eos_token_id)
            cur_lab.append(-100)
    flush()
    return bins


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(Path(__file__).resolve().parents[1] / "models" / "v6-fp16"))
    ap.add_argument("--data", nargs="+", required=True)
    ap.add_argument("--val-data", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--r", type=int, default=32)
    ap.add_argument("--alpha", type=int, default=64)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"])
    ap.add_argument("--save-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--fla-conv", action="store_true",
                    help="use FLA Triton causal_conv1d instead of the slow F.conv1d fallback")
    args = ap.parse_args()

    if args.fla_conv:
        from fla_conv_patch import enable as _enable_fla_conv
        _enable_fla_conv()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dtype = pick_dtype(args.dtype)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={dev} dtype={dtype} seq={args.seq}")

    tok = None
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    rows = []
    for p in args.data:
        rows += load_jsonl(p)
    random.shuffle(rows)
    bins = build_bins(rows, tok, args.seq)
    print(f"examples={len(rows)} bins={len(bins)} (~{len(bins) * args.seq / 1e6:.2f}M tokens)")

    val_bins = []
    for p in args.val_data:
        val_bins += build_bins(load_jsonl(p), tok, args.seq)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=dtype,
                             bnb_4bit_quant_storage=dtype)
    model = Qwen3_5ForCausalLM.from_pretrained(
        args.model, quantization_config=bnb, dtype=dtype,
        device_map={"": 0} if dev == "cuda" else "cpu", attn_implementation="sdpa")
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=args.r, lora_alpha=args.alpha, lora_dropout=args.dropout,
        bias="none", task_type="CAUSAL_LM", target_modules=TARGETS))
    model.print_trainable_parameters()

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=(dtype == torch.float16 and dev == "cuda"))
    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(
        len(bins) / args.grad_accum * args.epochs)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / max(1, args.warmup)) *
        (0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total_steps))))))
    print(f"total optimizer steps: {total_steps}")

    Path(args.out).mkdir(parents=True, exist_ok=True)
    start_step = 0
    if args.resume:
        model.load_adapter(args.resume, "default", is_trainable=True)
        meta_p = Path(args.resume) / "trainer_state.json"
        if meta_p.exists():
            start_step = json.loads(meta_p.read_text())["step"]
            if start_step >= total_steps:
                raise SystemExit(
                    f"resume adapter is already at step {start_step} but total_steps="
                    f"{total_steps}: nothing to train. Copy the adapter without "
                    f"trainer_state.json (or raise --epochs / --max-steps).")

    order = list(range(len(bins)))
    step, micro = start_step, 0
    running = 0.0
    t0 = time.time()
    model.train()
    while step < total_steps:
        if micro % len(bins) == 0:
            random.shuffle(order)
        ids, lab = bins[order[micro % len(bins)]]
        micro += 1
        x = torch.tensor([ids], device=dev)
        y = torch.tensor([lab], device=dev)
        loss = model(input_ids=x, labels=y).loss / args.grad_accum
        scaler.scale(loss).backward()
        running += loss.item()

        if micro % args.grad_accum == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            if step % args.log_every == 0:
                sec = (time.time() - t0) / args.log_every
                print(f"step {step}/{total_steps} loss {running:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {sec:.2f}s/step", flush=True)
                t0 = time.time()
            running = 0.0
            if step % args.save_every == 0 or step == total_steps:
                model.save_pretrained(args.out)
                (Path(args.out) / "trainer_state.json").write_text(
                    json.dumps({"step": step, "seq": args.seq, "r": args.r}))
                print(f"saved adapter at {args.out} (step {step})", flush=True)
                if val_bins:
                    model.eval()
                    with torch.no_grad():
                        vl = []
                        for vids, vlab in val_bins[:20]:
                            vx = torch.tensor([vids], device=dev)
                            vy = torch.tensor([vlab], device=dev)
                            vl.append(model(input_ids=vx, labels=vy).loss.item())
                    print(f"val loss {sum(vl) / len(vl):.4f}", flush=True)
                    model.train()

    model.save_pretrained(args.out)
    print("done ->", args.out)


if __name__ == "__main__":
    main()
