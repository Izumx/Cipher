"""Run the agent inside the mock environment (train/env.py) and collect traces.

Outcome-supervised: reward comes from the scenario's hidden check, not from a
reference trajectory. Winners (full multi-step transcripts) become SFT rows;
same-prompt win/lose pairs become preference data.

Usage:
  python train/env_rollout.py --gguf models\\gguf\\cipher-9b-v2-3-Q5_K_M.gguf --k 3
  python train/env_rollout.py --eval-only            # greedy pass rate
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "train"))
from env import AGENT_SYS, Env, parse_tool_call  # noqa: E402

SERVER = ROOT / "_env" / "llamacpp" / "bin" / "llama-server.exe"
TR = "<tool_response>\n{}\n</tool_response>"


def wait_health(port, proc, tries=180):
    for _ in range(tries):
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        if proc.poll() is not None:
            raise SystemExit("server died")
        time.sleep(1)
    raise SystemExit("server timeout")


def make_ask(port, temp, max_tokens, timeout=180):
    def ask(messages):
        body = json.dumps({"model": "cipher", "temperature": temp, "top_p": 0.95,
                           "max_tokens": max_tokens, "messages": messages}).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return (json.loads(r.read())["choices"][0]["message"].get("content") or "").strip()
    return ask


def run_episode(ask, scenario):
    env = Env(scenario)
    messages = [{"role": "system", "content": AGENT_SYS},
                {"role": "user", "content": scenario["goal"]}]
    final = ""
    for _ in range(scenario.get("max_steps", 6)):
        text = ask(messages)
        call = parse_tool_call(text)
        if not call:
            final = text
            break
        name, args = call
        obs = env.call(name, args)
        messages.append({"role": "assistant", "content": text})
        messages.append({"role": "user", "content": TR.format(obs)})
    reward = 1.0 if env.check(final) else 0.0
    messages.append({"role": "assistant", "content": final})
    return reward, messages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(ROOT / "models" / "gguf" /
                                          "cipher-9b-v2-3-Q5_K_M.gguf"))
    ap.add_argument("--tasks", default=str(ROOT / "data" / "env_tasks.jsonl"))
    ap.add_argument("--out-winners", default=str(ROOT / "data" / "env_winners.jsonl"))
    ap.add_argument("--out-pairs", default=str(ROOT / "data" / "env_pairs.jsonl"))
    ap.add_argument("--out-rollouts", default=str(ROOT / "data" / "env_rollouts.jsonl"))
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=220)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--port", type=int, default=8086)
    ap.add_argument("--ctx", type=int, default=6144)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    tasks = [json.loads(l) for l in open(args.tasks, encoding="utf-8") if l.strip()]
    if args.limit:
        tasks = tasks[:args.limit]

    log = open(ROOT / "adapters" / "env_server.log", "w", encoding="utf-8")
    # llama-server runs with cwd=bin/, so pass an absolute model path.
    gguf = str(Path(args.gguf).resolve())
    proc = subprocess.Popen(
        [str(SERVER), "-m", gguf, "-c", str(args.ctx), "-ngl", "99",
         "--port", str(args.port), "--host", "127.0.0.1", "--jinja", "--no-webui"],
        stdout=log, stderr=subprocess.STDOUT, cwd=str(SERVER.parent))

    winners, pairs, rollouts = [], [], []
    try:
        wait_health(args.port, proc)
        ask = make_ask(args.port, 0.0 if args.eval_only else args.temp, args.max_tokens)
        k = 1 if args.eval_only else args.k
        t0 = time.time()
        for i, sc in enumerate(tasks, 1):
            eps = [run_episode(ask, sc) for _ in range(k)]
            rewards = [r for r, _ in eps]
            rollouts.append({"id": sc["id"], "goal": sc["goal"],
                             "rewards": rewards})
            best = max(eps, key=lambda e: e[0])
            worst = min(eps, key=lambda e: e[0])
            if best[0] >= 1.0:
                winners.append({"messages": best[1], "source": "env_self"})
            if best[0] > worst[0]:
                pairs.append({"messages": best[1][:2], "chosen": best[1][2]["content"],
                              "rejected": worst[1][2]["content"]})
            if i % 10 == 0:
                solved = sum(1 for r in rollouts if max(r["rewards"]) >= 1.0)
                print(f"{i}/{len(tasks)} solved={solved} winners={len(winners)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
        n = len(rollouts)
        greedy = sum(1 for r in rollouts if max(r["rewards"]) >= 1.0)
        print(f"solved {greedy}/{n} = {greedy/max(1,n):.1%}")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    for path, data in ((args.out_winners, winners), (args.out_pairs, pairs),
                       (args.out_rollouts, rollouts)):
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"winners={len(winners)} pairs={len(pairs)} -> {args.out_winners}")


if __name__ == "__main__":
    main()
