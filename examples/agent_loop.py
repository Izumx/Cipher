"""Minimal Cipher agent loop: parse a tool call, run it, feed the result back.

The model answers with JSON inside `<tool_call>...</tool_call>`. A real agent
executes it and sends the output back as a `<tool_response>` user turn; the model
must then decide the *next* step (not summarize) until the task is done.

This example uses a mock executor so it is safe to run anywhere. Swap
`MockExecutor.run` for your sandbox.

    llama-server -m cipher-dpo-v23-Q5_K_M.gguf -c 8192 -ngl 99 --jinja
    python examples/agent_loop.py --task "Scan 10.0.0.5 and identify versions"

Requires: openai>=1.0
"""
from __future__ import annotations

import argparse
import json
import re

SYSTEM = (
    "You are Cipher, an autonomous security engineer. Tools: shell, python, "
    "http_get, read_file, write_file. Call ONE tool per step as "
    '<tool_call>{"name":...,"arguments":{...}}</tool_call>, wait for the tool '
    "response, then continue. Do not stop until the task is complete."
)


def parse_calls(text: str) -> list[dict]:
    """Balanced-brace extraction (a regex breaks on f-strings and dict literals)."""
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
            try:
                out.append(json.loads(text[start:i + 1], strict=False))
            except json.JSONDecodeError:
                pass
    return out


class MockExecutor:
    """Canned responses so the example never touches the host."""

    OUTPUTS = {
        "nmap -sT 10.0.0.5": "22/tcp open ssh\n80/tcp open http\n",
        "nmap -sV 10.0.0.5": "22/tcp open ssh OpenSSH 8.9p1\n80/tcp open http nginx 1.24.0\n",
        "curl -sI http://10.0.0.5": "HTTP/1.1 200 OK\nServer: nginx/1.24.0\n",
        "read_file /etc/ssh/sshd_config": "PasswordAuthentication yes\nPermitRootLogin yes\n",
    }

    def run(self, name: str, args: dict) -> str:
        if name == "shell":
            cmd = args.get("cmd") or args.get("command") or ""
            return self.OUTPUTS.get(cmd.strip(), f"(mock) ran: {cmd}\nexit 0\n")
        if name == "read_file":
            path = args.get("path") or ""
            return self.OUTPUTS.get(f"read_file {path}", f"(mock) contents of {path}\n")
        return f"(mock) {name} {json.dumps(args, ensure_ascii=False)}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="cipher")
    ap.add_argument("--task", default="Scan 10.0.0.5 and identify service versions.")
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--temperature", type=float, default=0.2)
    args = ap.parse_args()

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key="x")
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": args.task}]
    executor = MockExecutor()

    for step in range(1, args.max_steps + 1):
        reply = client.chat.completions.create(
            model=args.model, messages=messages, temperature=args.temperature,
        ).choices[0].message.content or ""
        print(f"\n[{step}] model: {reply.strip()[:400]}")

        calls = parse_calls(reply)
        if not calls:
            print("\nfinal answer (no tool call) — task finished")
            break

        messages.append({"role": "assistant", "content": reply})
        for call in calls[:1]:  # one call per step
            name = call.get("name") or "?"
            tool_args = call.get("arguments") or {}
            if isinstance(tool_args, str):
                tool_args = {"cmd": tool_args}
            output = executor.run(name, tool_args)
            print(f"[{step}] tool  : {name} -> {output.strip()[:200]}")
            messages.append({
                "role": "user",
                "content": f"<tool_response>\n{output}\n</tool_response>",
            })


if __name__ == "__main__":
    main()
