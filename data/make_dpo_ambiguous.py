"""DPO pairs for the "summarise instead of continue" failure.

chosen   = canonical next tool call (validated against the task's expect block)
rejected = the model's own greedy answer on that exact prompt (a summary)

The rejected side is real, not synthetic: data/amb_greedy.jsonl comes from
running the current model (v2.4 Q5) on data/tasks_ambiguous.jsonl with
temperature 0. Pairs are only emitted when the model actually failed, so the
gradient targets the observed mistake.

Run:
  python train/rft.py --gguf ... --tasks data/tasks_ambiguous.jsonl --k 1 \
      --temp 0.0 --out-rollouts data/amb_greedy.jsonl
  python data/make_dpo_ambiguous.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "train"))
from build_continue_dpo import pick  # noqa: E402
from verifier import check_expect  # noqa: E402


def call_text(expect):
    c = pick(expect)
    if c is None:
        return None
    return f"<tool_call>{json.dumps(c, ensure_ascii=False)}</tool_call>"


def main():
    src = (Path(sys.argv[1]) if len(sys.argv) > 1
           else ROOT / "data" / "amb_greedy.jsonl")
    out_path = (Path(sys.argv[2]) if len(sys.argv) > 2
                else ROOT / "data" / "dpo_ambiguous.jsonl")
    tasks = [json.loads(l) for l in open(ROOT / "data" / "tasks_ambiguous.jsonl",
                                         encoding="utf-8") if l.strip()]
    roll = {r["id"]: r for r in
            (json.loads(l) for l in open(src, encoding="utf-8") if l.strip())}
    rows, skipped = [], 0
    for t in tasks:
        r = roll.get(t["id"])
        if not r or not r["samples"]:
            skipped += 1
            continue
        sample = r["samples"][0]
        rejected = (sample.get("text") or "").strip()
        if sample["reward"] >= 1.0 or not rejected:
            skipped += 1
            continue
        chosen = call_text(t["expect"])
        if not chosen:
            skipped += 1
            continue
        ok, _ = check_expect(chosen, t["expect"])
        if not ok:
            skipped += 1
            continue
        # the rejected text must genuinely fail, otherwise the pair is noise
        ok_r, _ = check_expect(rejected, t["expect"])
        if ok_r:
            skipped += 1
            continue
        rows.append({"messages": t["messages"], "chosen": chosen,
                     "rejected": rejected, "source": "ambiguous_dpo",
                     "family": t["id"]})
    out = out_path
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} pairs ({skipped} skipped) -> {out}")
    if rows:
        print("chosen   :", rows[0]["chosen"][:110])
        print("rejected :", rows[0]["rejected"][:110])


if __name__ == "__main__":
    main()
