"""Build DPO pairs for the strict-continuation failure.

chosen   = a next tool call that satisfies the relevance check
rejected = a plain summary of the tool output with no tool call

This is the fallback if GRPO on the continuation bank shows no movement: DPO
needs no reward variance and is much cheaper than sampling. Only points whose
next action is genuinely required are used (same bank as data/tasks_continue).

Run:  python data/build_continue_dpo.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "data"))
sys.path.insert(0, str(ROOT / "train"))
from check_continue import CANDS, PATHS, URLS  # noqa: E402
from verifier import check_expect  # noqa: E402


def pick(expect):
    """Return a canonical tool call (as JSON text) for this expect block."""
    tool = expect["tool"]
    if tool == "write_file":
        path = next((p for p in PATHS
                     if re.search(expect.get("path_regex", "."), p, re.I)), "/tmp/file")
        return {"name": "write_file", "arguments": {"path": path,
                                                   "content": "hardened\n"}}
    if tool == "http_get":
        url = next((u for u in URLS
                    if re.search(expect.get("url_regex", "."), u, re.I)),
                   "http://127.0.0.1/")
        return {"name": "http_get", "arguments": {"url": url}}
    rx = expect.get("cmd_regex")
    cmd = next((c for c in CANDS if not rx or re.search(rx, c, re.I)), None)
    if cmd is None and rx and "hostNetwork" in rx:
        # grep for the manifest key inside the directory named by the regex
        m = re.search(r"find\.\*?(/[\w./-]+)", rx)
        cmd = f"grep -rn hostNetwork {m.group(1) if m else '/app/helm'}"
    if cmd is None:
        return None
    return {"name": "shell", "arguments": {"cmd": cmd}}


def summarize(obs, limit=220):
    body = re.sub(r"</?tool_response>", "", obs or "")
    body = " ".join(body.split())
    return f"Р“РѕС‚РѕРІРѕ. {body[:limit]}"


def main():
    tasks = [json.loads(l) for l in open(ROOT / "data" / "tasks_continue.jsonl",
                                         encoding="utf-8") if l.strip()]
    rows, failed = [], 0
    for t in tasks:
        call = pick(t["expect"])
        if call is None:
            failed += 1
            continue
        chosen = f"<tool_call>{json.dumps(call, ensure_ascii=False)}</tool_call>"
        ok, reason = check_expect(chosen, t["expect"])
        if not ok:
            failed += 1
            continue
        rows.append({
            "messages": t["messages"],
            "chosen": chosen,
            "rejected": summarize(t["messages"][-1]["content"]),
            "source": "continuation_dpo",
        })
    out = ROOT / "data" / "dpo_continue.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} pairs ({failed} skipped) -> {out}")


if __name__ == "__main__":
    main()
