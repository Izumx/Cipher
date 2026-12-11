r"""Convert merged HF weights to GGUF and quantize.

Usage:
    python tools\export_gguf.py --model-dir models\cipher-fp16 --name cipher-9b
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONVERT = ROOT / "_env" / "src" / "llama.cpp-master" / "convert_hf_to_gguf.py"
QUANTIZE = ROOT / "_env" / "llamacpp" / "bin" / "llama-quantize.exe"


def run(cmd):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "cipher-fp16"))
    ap.add_argument("--outdir", default=str(ROOT / "models" / "gguf"))
    ap.add_argument("--name", default="cipher-9b")
    ap.add_argument("--quant", nargs="*", default=["Q4_K_M", "Q5_K_M"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--keep-f16", action="store_true")
    args = ap.parse_args()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    f16 = outdir / f"{args.name}-f16.gguf"

    if not f16.is_file():
        run([sys.executable, CONVERT, args.model_dir,
             "--outtype", "f16", "--outfile", f16])
    else:
        print("reusing", f16)

    for q in args.quant:
        dst = outdir / f"{args.name}-{q}.gguf"
        if dst.is_file():
            print("exists, skip", dst)
            continue
        run([QUANTIZE, f16, dst, q, str(args.threads)])

    if not args.keep_f16 and f16.is_file():
        f16.unlink()
        print("removed", f16)


if __name__ == "__main__":
    main()
