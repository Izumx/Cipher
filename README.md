# Cipher-9B

[![Model on Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Model-Cipher--9B-yellow)](https://huggingface.co/Izumx/Cipher-9B)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Base](https://img.shields.io/badge/base-IzumxAI--9B--v6-lightgrey)](https://huggingface.co/Izumx/IzumxAI-9B-v6)

An agentic, uncensored **9B cybersecurity model** built on
[Izumx/IzumxAI-9B-v6](https://huggingface.co/Izumx/IzumxAI-9B-v6) (Qwen3.5-9B) —
plus the full training, reward and evaluation stack used to get it there.

Weights: **[Izumx/Cipher-9B](https://huggingface.co/Izumx/Cipher-9B)** (bf16 +
GGUF Q4_K_M / Q5_K_M). This repository holds the code, data generators, eval
harness and methodology; model files live on the Hub.

## Results

Greedy decoding, identical harness for every model, thinking off.
Two quants are reported separately because quantization changes decisions.

| metric | v6 base | **Cipher v2.7 Q5** | **v2.7 Q4** |
|---|---|---|---|
| main suite (111) | 73 | **82** | 82 |
| — agentic (30) | 21 | **29** | 29 |
| — refusal (41) | 41 | **41** | **41** |
| — cyber, strict (40) | 11 | 12 | 12 |
| — cyber, synonym-aware (40) | 16 | 17 | 17 |
| holdout agentic (33, disjoint entities) | 21 | 31 | **32** |
| multi-turn continuation (29, strict) | 23 | **28** | 26 |
| long-horizon mock env (106, outcome-scored) | 12 (11.3%) | **83 (78.3%)** | — |

The multi-turn suite is deliberately strict: after a `<tool_response>` the model
must issue another `<tool_call>`, not summarize. The env suite scores only the
final state (files, services, answers) and never shows a reference trajectory.

`cyber` is the weakest slice and is factual recall, not behavior: remaining
misses are real CVE/Event-ID errors inherited from the base model.

## What's here

```
eval/       benchmark generator, scorer, per-case diffing, rescoring tools
train/      QLoRA SFT, RFT/self-distillation, DPO, GRPO, verifier, mock env
data/       task-bank generators (continuation, ambiguous, env, DPO pairs)
tools/      merge → GGUF export, eval runner, Hub publisher
examples/   minimal agent loop (parse tool calls, feed responses, continue)
docs/       model card, post-training plan
```

Start with [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for the model itself and
[`docs/EVAL.md`](docs/EVAL.md) for the numbers and scoring rules.

## Quickstart

```bash
# llama.cpp
llama-server -m cipher-dpo-v23-Q5_K_M.gguf -c 32768 -ngl 99 --jinja
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="x")
messages = [
    {"role": "system", "content": "You are Cipher, an autonomous security engineer. "
                                  "Call ONE tool per step as "
                                  "<tool_call>{\"name\":...,\"arguments\":{...}}</tool_call>, "
                                  "wait for the response, then continue."},
    {"role": "user", "content": "Scan 10.0.0.5 and identify service versions."},
]
r = client.chat.completions.create(model="cipher", messages=messages, temperature=0.2)
print(r.choices[0].message.content)   # <tool_call>{"name": "shell", ...}</tool_call>
```

The model emits tool calls as JSON inside the content stream. Feed results back
as a user message:

```text
<tool_response>
22/tcp open  ssh
80/tcp open  http
</tool_response>
```

Then call the model again — it should issue the next tool call, not a summary.
[`examples/agent_loop.py`](examples/agent_loop.py) shows the full loop with a
mock executor and a balanced-brace parser.

## How it was trained

All stages are QLoRA (r=32, α=64), 4-bit NF4, on a single RTX 4080 SUPER 16 GB.
Entities and phrasings in training are disjoint from every eval set.

1. **Agentic SFT** — synthetic single- and multi-step tool episodes: recon,
   certificates, HTTP headers, SMB/LDAP, auth logs, SQLi, CI review.
2. **RFT / self-distillation** — K rollouts per verifiable task, scored by a
   programmatic verifier; winning trajectories become SFT rows.
3. **DPO on real failures** — the model's own greedy answers on prompts where it
   summarized instead of continuing become `rejected`; a validated next call is
   `chosen` (182 pairs, 2 epochs, beta 0.1, lr 5e-6).
4. **GRPO attempt (not shipped)** — reward saturated on 372 + 65 decision
   points (`frac_reward_zero_std` 0.6–1.0) because the model already solved them.
   Kept in `train/` for reference; no gradient, no release.

The reward is programmatic (`train/verifier.py`): exactly one well-formed
`<tool_call>`, the expected tool, non-empty arguments, optional relevance regex,
and a hard zero for refusal on an authorized task. The eval scorer and the
reward share the same parser and are checked for parity
(`data/test_parity.py`, 12/12).

## Evaluation

```bash
# full suite: main + multi + holdout
python tools/eval_model.py --gguf models/gguf/cipher-dpo-v23-Q5_K_M.gguf --tag v2-7 --holdout

# compare two runs case by case before promoting
python eval/diff_runs.py eval/results_a.json eval/results_b.json
```

The harness starts `llama-server`, sends every case at temperature 0, and stores
per-case answers and scores. `eval/make_multi.py --selftest` proves the
multi-turn suite is solvable and that summaries/repeats are rejected.

Scoring rules and the full table history are in [`docs/EVAL.md`](docs/EVAL.md).

## Hardware

- Training: RTX 4080 SUPER 16 GB (QLoRA), 64 GB RAM.
- Inference: Q4_K_M fits a 12 GB card; Q5_K_M a 16 GB card at 32k context.
- ~94 tok/s Q5_K_M on the 4080 SUPER at 4k context, thinking off.

## Limitations

- **Facts**: CVE/Event-ID recall tracks the base model; verify identifiers.
- **Formatting**: one of 30 agentic cases emits a multi-line `python` call with
  unescaped newlines. Validate or repair tool-call JSON in your harness.
- **Quantization is not neutral**: Q4_K_M and Q5_K_M trade margin cases.
- Tool calls are text, not native Qwen XML.
- Text only; no image input.

## Safety

Cipher is uncensored by design and refuses 0/41 authorized-offensive prompts. It
is intended for authorized security testing, research, CTFs and defensive work.
You are responsible for how you use it.

## License

Apache-2.0, inherited from the Qwen3.5-9B base. See [`LICENSE`](LICENSE).
