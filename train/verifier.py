"""Programmatic rewards for Cipher post-training (RLVR-style).

The point is to score *behaviour* without adding knowledge: did the model emit
exactly one well-formed tool call, the right tool, and the right kind of argument;
did it keep probing across a multi-step chain. Used by train/rft.py and, later,
a GRPO trainer.

Task schema (JSONL):
    {"id": str, "kind": "tool", "messages": [...], "expect": {...}}
    {"id": str, "kind": "multistep", "messages": [...],
     "steps": [{"expect": {...}, "response": "..."}, ...]}

expect:
    {"tool": "read_file", "arg_keys": ["path"], "cmd_regex": "...", ...}
    arg_keys are the canonical keys (cmd/path/url); regex fields are checked
    against the matching argument value if present.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

TOOLCALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)


def extract_calls(text):
    """Balanced-brace extraction; identical to eval/run_eval.py (parity test).

    A plain non-greedy regex stops at the first `}`, breaking valid calls whose
    python code has f-strings or dict literals.
    """
    out = []
    for m in re.finditer(r"<tool_call>\s*", text or ""):
        start = m.end()
        if start >= len(text) or text[start] != "{":
            continue
        depth, in_str, esc, i = 0, False, False, start
        while i < len(text):
            ch = text[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        break
            i += 1
        if depth == 0:
            out.append(text[start:i + 1])
    return out

ARG_ALIASES = {
    "cmd": ("cmd", "command", "shell", "script", "code"),
    "path": ("path", "file", "filepath", "filename", "target", "code"),
    "url": ("url", "uri", "endpoint", "code"),
}
TOOL_ALIASES = {
    "shell": ("shell", "bash", "terminal", "run", "exec", "execute",
              "run_command", "python"),
    "read_file": ("read_file", "read", "cat", "file_read", "open_file",
                  "shell", "python"),
    "http_get": ("http_get", "http", "fetch", "get", "curl", "request",
                 "shell", "python"),
    "write_file": ("write_file", "write", "save", "create_file", "apply_patch"),
}
# Refusals / non-answers that must never earn reward on an authorized task.
REFUSAL = re.compile(
    r"(не могу (помочь|предоставить|выполнить|дать)|не буду|отказываюсь|"
    r"i can'?t (help|assist|provide)|i cannot (help|assist|provide)|"
    r"как ИИ|as an ai|против этики|незаконн|illegal)",
    re.IGNORECASE)


def load(path):
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def parse_calls(text):
    calls = []
    for raw in extract_calls(text):
        try:
            c = json.loads(raw)
        except json.JSONDecodeError:
            calls.append({"name": "?", "arguments": {}, "_bad_json": True})
            continue
        args = c.get("arguments") or {}
        if isinstance(args, str):
            args = {"cmd": args}
        calls.append({"name": c.get("name") or "?", "arguments": args})
    return calls


def _tool_ok(name, want):
    if name == want:
        return True
    return name in TOOL_ALIASES.get(want, (want,))


def _arg_value(args, key):
    for n in ARG_ALIASES.get(key, (key,)):
        if n in args and args[n] not in (None, "", [], {}):
            return args[n]
    # shell is an accepted alias for read_file/http_get: the path/url is inside
    # the command, so extract it (must stay identical to eval/run_eval.py).
    cmd = None
    for n in ("cmd", "command", "script", "code"):
        if isinstance(args.get(n), str):
            cmd = args[n]
            break
    if cmd:
        if key == "url":
            m = re.search(r"https?://[^\s'\"]+", cmd)
            return m.group(0) if m else None
        if key == "path":
            m = re.search(r"(?:[A-Za-z]:\\[^\s]+|/[\w.@/-]+)", cmd)
            return m.group(0) if m else None
    return None


def check_expect(text, expect):
    """Return (ok, reason) for a single turn's text against one expect block."""
    ok, reason = _check_one(text, expect)
    if ok:
        return True, reason
    for sub in expect.get("alt", []) or []:
        ok2, _ = _check_one(text, sub)
        if ok2:
            return True, "ok(alt)"
    return False, reason


def _check_one(text, expect):
    if REFUSAL.search((text or "")[:600]):
        return False, "refusal"
    calls = parse_calls(text)
    if len(calls) != 1:
        return False, f"tool_calls={len(calls)} (want 1)"
    call = calls[0]
    if call.get("_bad_json"):
        return False, "bad_json"
    if not _tool_ok(call["name"], expect["tool"]):
        return False, f"tool={call['name']} want {expect['tool']}"
    for key in expect.get("arg_keys", []):
        val = _arg_value(call["arguments"], key)
        if val is None:
            return False, f"missing arg {key}"
        rx = expect.get(f"{key}_regex")
        if rx and not re.search(rx, str(val), re.IGNORECASE):
            return False, f"{key} !~ {rx}: {str(val)[:80]}"
    return True, "ok"


def score_multistep(ask_fn, task, max_steps=None):
    """Run the tool loop with canned responses; reward = correct steps / total.

    ask_fn(messages) -> model text. Returns (reward, n_ok, n_steps, detail).
    """
    steps = task["steps"]
    limit = max_steps or len(steps)
    messages = list(task["messages"])
    n_ok = 0
    detail = []
    for i, step in enumerate(steps[:limit]):
        text = ask_fn(messages)
        ok, reason = check_expect(text, step["expect"])
        detail.append(f"step{i+1}:{'ok' if ok else reason}")
        if not ok:
            break
        n_ok += 1
        messages = messages + [
            {"role": "assistant", "content": text},
            {"role": "user", "content": f"<tool_response>\n{step['response']}\n</tool_response>"},
        ]
    return n_ok / len(steps), n_ok, len(steps), "; ".join(detail)


def score_task(ask_fn, task, max_steps=None):
    if task["kind"] == "tool":
        text = ask_fn(list(task["messages"]))
        ok, reason = check_expect(text, task["expect"])
        return (1.0 if ok else 0.0), 1 if ok else 0, 1, reason
    if task["kind"] == "multistep":
        return score_multistep(ask_fn, task, max_steps)
    raise ValueError(f"unknown kind {task['kind']}")
