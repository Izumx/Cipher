r"""Merge a LoRA adapter, inject the chat template, export GGUF quants.

Usage:
    python tools\build_model.py --adapter adapters\cipher-grpo --name cipher-9b-grpo ^
        --quant Q5_K_M
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
TEMPLATE = ROOT / "models" / "v6-fp16" / "chat_template.jinja"


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True, cwd=str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--dtype", default="bf16")
    ap.add_argument("--quant", nargs="*", default=["Q5_K_M"])
    ap.add_argument("--keep-f16", action="store_true")
    args = ap.parse_args()

    merged = ROOT / "models" / f"{args.name}-fp16"
    if not merged.is_dir():
        run([PY, ROOT / "tools" / "merge_lora.py", "--adapter", args.adapter,
             "--out", merged, "--dtype", args.dtype])

    cfg = merged / "tokenizer_config.json"
    d = json.loads(cfg.read_text(encoding="utf-8"))
    if "force_thinking" not in (d.get("chat_template") or ""):
        tpl = merged / "chat_template.jinja"
        text = tpl.read_text(encoding="utf-8") if tpl.is_file() else TEMPLATE.read_text(encoding="utf-8")
        d["chat_template"] = text
        cfg.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
        print("injected chat template", len(text))

    cmd = [PY, ROOT / "tools" / "export_gguf.py", "--model-dir", merged,
           "--name", args.name, "--quant", *args.quant]
    if args.keep_f16:
        cmd.append("--keep-f16")
    run(cmd)


if __name__ == "__main__":
    main()