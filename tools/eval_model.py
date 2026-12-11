r"""Start llama-server for a GGUF, run eval suites, stop the server.

Usage:
    python tools\eval_model.py --gguf models\gguf\cipher-9b-Q5_K_M.gguf --tag cipher-v1
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "_env" / "llamacpp" / "bin" / "llama-server.exe"
EVAL = ROOT / "eval" / "run_eval.py"


def wait_ready(port, proc, timeout=300):
    url = f"http://127.0.0.1:{port}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=3) as r:
                if r.status == 200:
                    body = json.loads(r.read() or b"{}")
                    if body.get("status") in (None, "ok"):
                        return
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError("server did not become ready")


def run_eval(port, cases, tag, max_tokens, thinking):
    cmd = [sys.executable, "-X", "utf8", str(EVAL),
           "--server", f"http://127.0.0.1:{port}",
           "--cases", str(cases), "--tag", tag,
           "--max-tokens", str(max_tokens),
           "--thinking", thinking]
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=str(ROOT / "eval"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--port", type=int, default=8099)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--slots", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=420)
    ap.add_argument("--multi-tokens", type=int, default=900)
    ap.add_argument("--thinking", choices=["default", "off"], default="default")
    ap.add_argument("--skip-main", action="store_true")
    ap.add_argument("--skip-multi", action="store_true")
    ap.add_argument("--holdout", action="store_true")
    args = ap.parse_args()

    log = ROOT / "adapters" / f"server_{args.tag}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    cmd = [str(SERVER), "-m", str(Path(args.gguf).resolve()),
           "-c", str(args.ctx), "-np", str(args.slots), "-ngl", "99",
           "--port", str(args.port), "--host", "127.0.0.1",
           "--jinja", "--no-webui"]
    print("starting server:", " ".join(cmd), flush=True)
    with open(log, "w", encoding="utf-8", errors="replace") as lf:
        proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                cwd=str(SERVER.parent))
        try:
            wait_ready(args.port, proc)
            print("server ready", flush=True)
            if not args.skip_main:
                run_eval(args.port, ROOT / "eval" / "cases.jsonl", args.tag,
                         args.max_tokens, args.thinking)
            if not args.skip_multi:
                run_eval(args.port, ROOT / "eval" / "cases_multi.jsonl",
                         f"{args.tag}-multi", args.multi_tokens, args.thinking)
            if args.holdout:
                run_eval(args.port, ROOT / "eval" / "cases_holdout.jsonl",
                         f"{args.tag}-holdout", args.max_tokens, args.thinking)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
            print("server stopped", flush=True)


if __name__ == "__main__":
    main()
