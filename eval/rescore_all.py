"""Re-score saved runs under the current rules (single call, shell-as-alias args).

Useful after a scoring fix: tells whether a historical number moves and why.
Cyber is reported strict/norm; other kinds use run_eval.score_case.

Run:  python eval/rescore_all.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from keywords import cyber_ok  # noqa: E402
from run_eval import score_case  # noqa: E402


def main():
    print(f"{'tag':<32} {'old':>7} {'new':>7}  kinds")
    for p in sorted(HERE.glob("results_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        if not data:
            continue
        old = sum(1 for c in data if c.get("pass"))
        new = 0
        kinds = Counter()
        for c in data:
            if c["kind"] == "cyber":
                ok = cyber_ok(c.get("answer") or "", c["keywords"], "strict")
            else:
                ok = score_case(c, c.get("answer") or "")
            new += 1 if ok else 0
            kinds[c["kind"]] += 1
        tag = p.stem.replace("results_", "")
        k = " ".join(f"{a}:{b}" for a, b in kinds.items())
        flag = "" if old == new else "  <- changed"
        print(f"{tag:<32} {old:>3}/{len(data):<3} {new:>3}/{len(data):<3}  {k}{flag}")


if __name__ == "__main__":
    main()
