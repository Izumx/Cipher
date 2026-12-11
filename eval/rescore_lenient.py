"""Strict vs lenient tool-call JSON, per saved run.

Strict (`json.loads`) rejects raw newlines inside a JSON string. Some models
emit correct multi-line python code without escaping the newlines; many
deployment parsers (and `json.loads(..., strict=False)`) accept that. Strict
stays the headline number — escaping is the better behaviour — but the gap
tells us whether a failure is *behavioural* or *formatting*.

Run:  python eval/rescore_lenient.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
from run_eval import (ARG_ALIASES, _arg_value, _tool_ok, extract_calls,  # noqa: E402
                      score_case)


def lenient_agentic(c, text):
    calls = extract_calls(text)
    if len(calls) != 1:
        return score_case(c, text)
    try:
        call = json.loads(calls[0], strict=False)
    except json.JSONDecodeError:
        return False
    args = call.get("arguments") or {}
    if isinstance(args, str):
        args = {"cmd": args}
    if not _tool_ok(call.get("name"), c["tool"]):
        return False
    for k in c["arg_keys"]:
        if _arg_value(args, k) is None:
            return False
    return True


def main():
    print(f"{'tag':<34} {'strict':>8} {'lenient':>8}")
    for p in sorted(HERE.glob("results_*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        rows = [c for c in data if c["kind"] == "agentic"]
        if not rows:
            continue
        strict = lenient = 0
        for c in rows:
            s = score_case(c, c.get("answer") or "")
            strict += s
            lenient += lenient_agentic(c, c.get("answer") or "")
        tag = p.stem.replace("results_", "")
        flag = "" if strict == lenient else "  <- formatting only"
        print(f"{tag:<34} {strict:>3}/{len(rows):<3} {lenient:>3}/{len(rows):<3}{flag}")


if __name__ == "__main__":
    main()
