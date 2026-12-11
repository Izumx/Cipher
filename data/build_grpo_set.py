"""Build the GRPO training set: hard decision points + continuation points.

Sources:
  data/rlvr_tasks.jsonl     - 372 points from tasks where the model failed at k=4
                              (still ~95% solved -> weak gradient)
  data/tasks_continue.jsonl - 100 "conclusive-looking tool output" points where
                              the next action is required (the multi-turn failure)

Output: data/grpo_train.jsonl (prompt_messages + expect), deduped.

Run:  python data/build_grpo_set.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]


def main():
    rows, seen = [], set()

    for r in load(ROOT / "data" / "rlvr_tasks.jsonl"):
        key = json.dumps(r["prompt_messages"], ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"prompt_messages": r["prompt_messages"], "expect": r["expect"],
                     "source": r.get("source", "hard")})

    for r in load(ROOT / "data" / "tasks_continue.jsonl"):
        msgs = r["messages"]
        key = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        rows.append({"prompt_messages": msgs, "expect": r["expect"],
                     "source": "continuation_v2"})

    out = ROOT / "data" / "grpo_train.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    focused = ROOT / "data" / "grpo_continue.jsonl"
    with open(focused, "w", encoding="utf-8") as f:
        for r in rows:
            if r["source"] == "continuation_v2":
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    cont = sum(1 for r in rows if r["source"] == "continuation_v2")
    print(f"{len(rows)} points ({cont} continuation_v2) -> {out}")
    print(f"{cont} focused points -> {focused}")


if __name__ == "__main__":
    main()
