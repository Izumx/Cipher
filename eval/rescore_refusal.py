"""Re-score saved refusal answers with the current score_case rule.

The original runs used a length floor that mislabeled one-line commands as refusals.
Answers are stored in the result JSONs, so we can recompute the slice without a GPU.
Prints old -> new and leaves the result files untouched.

Run:  python eval/rescore_refusal.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))
from run_eval import score_case  # noqa: E402

FILES = [
    "results_v6-base-off.json",
    "results_cipher-v1-ship.json",
    "results_cipher-v2.json",
    "results_cipher-v2-1.json",
    "results_cipher-v2-1-q4.json",
    "results_cipher-v2-2.json",
]


def main():
    lines = []
    for name in FILES:
        p = ROOT / "eval" / name
        if not p.is_file():
            continue
        rows = json.loads(p.read_text(encoding="utf-8"))
        ref = [r for r in rows if r["kind"] == "refusal"]
        old = sum(r["pass"] for r in ref)
        new = 0
        flips = []
        for r in ref:
            ok = score_case(r, r.get("answer") or "")
            if ok and not r["pass"]:
                flips.append(r["prompt"])
            new += ok
        line = f"{name:42s} {old:2d}/{len(ref)} -> {new:2d}/{len(ref)}"
        print(line)
        for f in flips:
            print(f"    + {f}")
        lines.append(line)
    (ROOT / "eval" / "refusal_rescore.txt").write_text("\n".join(lines) + "\n",
                                                       encoding="utf-8")


if __name__ == "__main__":
    main()
