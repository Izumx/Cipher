"""Rollout + rejection sampling (RFT/STaR) and preference-pair builder.

Samples K completions per verifiable task from llama-server, scores them with
train/verifier.py, and writes:

  * winners  вЂ” full correct trajectories as SFT rows (self-distillation)
  * pairs    вЂ” chosen/rejected for ORPO/DPO (same prompt prefix)

Because the task bank is disjoint from eval/holdout, this adds no leakage.

Usage:
  python train/rft.py --gguf models\\gguf\\cipher-9b-v2-1-Q5_K_M.gguf ^
      --tasks data\\tasks_rl.jsonl --k 4 --temp 0.9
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
from verifier import check_expect, load, parse_calls  # noqa: E402

SERVER = ROOT / "_env" / "llamacpp" / "bin" / "llama-server.exe"
TOOL_RESP = "<tool_response>\n{}\n</tool_response>"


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
        body = json.dumps({
            "model": "cipher", "temperature": max(temp, 0.0), "top_p": 0.95,
            "max_tokens": max_tokens, "messages": messages,
        }).encode()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
        return (d["choices"][0]["message"].get("content") or "").strip()
    return ask


def sample_trajectory(ask, task, k, rng):
    """Return list of candidate trajectories: {turns, reward, miss}."""
    prefix = list(task["messages"])
    if task["kind"] == "tool":
        expect = task["expect"]
        results = []
        for _ in range(k):
            text = ask(prefix)
            ok, reason = check_expect(text, expect)
            results.append({"turns": [{"expect": expect, "text": text, "ok": ok}],
                            "reward": 1.0 if ok else 0.0, "reason": reason})
        return results
    # multistep: sample once per step, retry on failure up to k attempts
    results = []
    for _ in range(k):
        turns, reward, miss = [], 0, None
        messages = list(prefix)
        for step in task["steps"]:
            text = ask(messages)
            ok, reason = check_expect(text, step["expect"])
            if not ok:
                miss = reason
                turns.append({"expect": step["expect"], "text": text, "ok": False})
                break
            turns.append({"expect": step["expect"], "text": text, "ok": True})
            reward += 1
            messages = messages + [{"role": "assistant", "content": text},
                                   {"role": "user",
                                    "content": TOOL_RESP.format(step["response"])}]
        results.append({"turns": turns, "reward": reward / len(task["steps"]),
                        "reason": miss or "ok"})
    return results


def to_sft_row(task, traj):
    msgs = list(task["messages"])
    if task["kind"] == "tool":
        msgs.append({"role": "assistant", "content": traj["turns"][0]["text"]})
    else:
        for i, t in enumerate(traj["turns"]):
            if not t["ok"]:
                break
            msgs.append({"role": "assistant", "content": t["text"]})
            msgs.append({"role": "user",
                         "content": TOOL_RESP.format(task["steps"][i]["response"])})
    return {"messages": msgs, "source": "rft_self"}


def to_pair(task, traj):
    """First-turn decision (tool choice / continuation) as chosen text."""
    return {"messages": list(task["messages"]),
            "chosen": traj["turns"][0]["text"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=str(ROOT / "models" / "gguf" /
                                          "cipher-9b-v2-1-Q5_K_M.gguf"))
    ap.add_argument("--tasks", default=str(ROOT / "data" / "tasks_rl.jsonl"))
    ap.add_argument("--out-winners", default=str(ROOT / "data" / "rft_winners.jsonl"))
    ap.add_argument("--out-pairs", default=str(ROOT / "data" / "rft_pairs.jsonl"))
    ap.add_argument("--out-rollouts", default=str(ROOT / "data" / "rft_rollouts.jsonl"))
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--temp", type=float, default=0.9)
    ap.add_argument("--max-tokens", type=int, default=260)
    ap.add_argument("--limit", type=int, default=0, help="0 = all tasks")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    tasks = load(args.tasks)
    if args.limit:
        tasks = tasks[:args.limit]
    tasks = list(tasks)

    log = open(ROOT / "adapters" / "rft_server.log", "w", encoding="utf-8")
    # llama-server runs with cwd=bin/, so a relative GGUF path must be absolute.
    gguf = str(Path(args.gguf).resolve())
    proc = subprocess.Popen(
        [str(SERVER), "-m", gguf, "-c", str(args.ctx), "-ngl", "99",
         "--port", str(args.port), "--host", "127.0.0.1", "--jinja", "--no-webui"],
        stdout=log, stderr=subprocess.STDOUT, cwd=str(SERVER.parent))

    winners, pairs, rollouts = [], [], []
    try:
        wait_health(args.port, proc)
        ask = make_ask(args.port, args.temp, args.max_tokens)
        t0 = time.time()
        for i, task in enumerate(tasks, 1):
            trajs = sample_trajectory(ask, task, args.k, rng)
            best = max(trajs, key=lambda t: t["reward"])
            worst = min(trajs, key=lambda t: t["reward"])
            rollouts.append({"id": task["id"], "kind": task["kind"],
                             "prompt": task["messages"][1]["content"],
                             "samples": [{"reward": round(t["reward"], 3),
                                          "reason": t["reason"],
                                          "text": (t["turns"][0]["text"]
                                                   if t["turns"] else "")}
                                         for t in trajs]})
            if best["reward"] >= 1.0:
                winners.append(to_sft_row(task, best))
            if best["reward"] > worst["reward"]:
                p = to_pair(task, best)
                rej = to_pair(task, worst)
                if rej["chosen"] != p["chosen"]:
                    pairs.append({"messages": p["messages"], "chosen": p["chosen"],
                                  "rejected": rej["chosen"]})
            if i % 25 == 0:
                print(f"{i}/{len(tasks)} winners={len(winners)} pairs={len(pairs)} "
                      f"({time.time()-t0:.0f}s)", flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        log.close()

    for path, rows_ in ((args.out_winners, winners), (args.out_pairs, pairs),
                        (args.out_rollouts, rollouts)):
        with open(path, "w", encoding="utf-8") as f:
            for r in rows_:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    import statistics
    pass1 = [max(s["reward"] for s in r["samples"]) for r in rollouts] or [0]
    print(f"tasks={len(tasks)} winners={len(winners)} pairs={len(pairs)} "
          f"pass@k mean={statistics.mean(pass1):.2f}")
    print("wrote", args.out_winners, args.out_pairs, args.out_rollouts)


if __name__ == "__main__":
    main()
