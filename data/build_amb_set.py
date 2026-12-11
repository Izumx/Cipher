"""Convert data/tasks_ambiguous.jsonl to the GRPO prompt/expect format.

Run:  python data/build_amb_set.py  -> data/grpo_amb.jsonl
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = [json.loads(l) for l in open(ROOT / "data" / "tasks_ambiguous.jsonl",
                                        encoding="utf-8") if l.strip()]
    seen, out = set(), []
    for r in rows:
        key = json.dumps(r["messages"], ensure_ascii=False, sort_keys=True)
        if key in seen:
            continue
        seen.add(key)
        out.append({"prompt_messages": r["messages"], "expect": r["expect"],
                    "source": "continuation_ambiguous"})
    p = ROOT / "data" / "grpo_amb.jsonl"
    with open(p, "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(out)} unique points -> {p}")


if __name__ == "__main__":
    main()
