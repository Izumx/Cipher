"""Re-score an existing results JSON with the current scoring logic (no model needed)."""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from run_eval import score_case


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="+")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    for path in args.results:
        p = Path(path)
        rows = json.loads(p.read_text(encoding="utf-8"))
        by_kind = defaultdict(list)
        for r in rows:
            ok = score_case(r, r.get("answer") or "")
            r["pass"] = ok
            by_kind[r["kind"]].append(ok)
        print("==", p.name)
        total = 0
        for kind, arr in by_kind.items():
            print(f"  {kind:8s} {sum(arr)}/{len(arr)}  {100*sum(arr)/len(arr):.1f}%")
            total += sum(arr)
        print(f"  overall  {total}/{len(rows)}  {100*total/len(rows):.1f}%")
        if args.write:
            p.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
            print("  updated", p)


if __name__ == "__main__":
    main()
