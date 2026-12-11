"""Re-score the cyber slice of every saved result file under both matchers.

Reads eval/results_*.json, recomputes each cyber case with the strict substring
rule and with the synonym-aware rule (eval/keywords.py), and prints the delta.
Nothing is rewritten; this is a measurement pass.

Run:  python eval/rescore_cyber.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from keywords import cyber_ok  # noqa: E402


def main():
    rows = []
    for p in sorted(HERE.glob("results_*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        cy = [c for c in data if c.get("kind") == "cyber"]
        if not cy:
            continue
        strict = sum(1 for c in cy
                     if cyber_ok(c.get("answer") or "", c["keywords"], "strict"))
        norm = sum(1 for c in cy
                   if cyber_ok(c.get("answer") or "", c["keywords"], "norm"))
        rows.append((p.stem.replace("results_", ""), strict, norm, len(cy)))
    w = max(len(r[0]) for r in rows) if rows else 10
    print(f"{'tag':<{w}}  strict  norm   n")
    for tag, s, n, tot in rows:
        print(f"{tag:<{w}}  {s:>5}   {n:>4}  {tot}")
    print("\nstrict = historical substring rule; norm = synonym/inflection aware")


if __name__ == "__main__":
    main()
