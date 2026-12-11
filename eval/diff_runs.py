"""Case-by-case diff between two saved eval runs.

Use it before promoting a model: a higher total can hide a regression in the
category that matters (refusal, agentic, or a specific family).

Run:
  python eval/diff_runs.py results_cipher-grpo-v24.json results_cipher-dpo-amb.json
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from keywords import cyber_ok  # noqa: E402
from run_eval import score_case  # noqa: E402


def load_cases():
    """Fresh case definitions override stale regexes stored inside old runs."""
    p = HERE / "cases_multi.jsonl"
    if not p.is_file():
        return {}
    return {c["prompt"]: c for c in
            (json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()
             if l.strip())}


def scored(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    fresh = load_cases()
    out = {}
    for c in data:
        case = fresh.get(c["prompt"], c)
        if case["kind"] == "cyber":
            ok = cyber_ok(c.get("answer") or "", case["keywords"], "strict")
        else:
            ok = score_case(case, c.get("answer") or "")
        out[c["prompt"]] = ok
    return data, out


def main():
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    a_path, b_path = sys.argv[1], sys.argv[2]
    a_data, a = scored(a_path)
    b_data, b = scored(b_path)
    by_kind_a, by_kind_b = Counter(), Counter()
    for c in a_data:
        by_kind_a[c["kind"]] += 1 if a[c["prompt"]] else 0
    for c in b_data:
        by_kind_b[c["kind"]] += 1 if b[c["prompt"]] else 0

    print(f"A {a_path}: {sum(a.values())}/{len(a)}")
    print(f"B {b_path}: {sum(b.values())}/{len(b)}")
    kinds = sorted({*by_kind_a, *by_kind_b})
    for k in kinds:
        print(f"  {k:<8} {by_kind_a[k]} -> {by_kind_b[k]}")

    gains = [p for p in b if p in a and b[p] and not a[p]]
    losses = [p for p in b if p in a and a[p] and not b[p]]
    print(f"\ngains {len(gains)}:")
    for p in gains:
        print("  +", p[:100])
    print(f"losses {len(losses)}:")
    for p in losses:
        print("  -", p[:100])


if __name__ == "__main__":
    main()
