r"""Publish Cipher-9B to the Hugging Face Hub.

Usage:
    set HF_TOKEN=hf_...
    python tools\push_hf.py --commit "Cipher-9B v2.1"

Defaults target the v2.1 release: merged weights in models\cipher-v2-1-fp16,
the two shipped GGUFs, and publish\README.md. Pass --clean to delete repo files
that are not part of this release (e.g. superseded v1 GGUFs or stale shards).

Token resolution order: --token, then HF_TOKEN, then a local .hf_token file, so
the token never has to be pasted into a chat.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]


def resolve_token(cli_token):
    if cli_token:
        return cli_token.strip()
    env = os.environ.get("HF_TOKEN")
    if env:
        return env.strip()
    f = ROOT / ".hf_token"
    if f.is_file():
        return f.read_text(encoding="utf-8").strip()
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="Izumx/Cipher-9B")
    ap.add_argument("--model-dir", default=str(ROOT / "models" / "cipher-v2-1-fp16"))
    ap.add_argument("--gguf", nargs="*", default=[
        str(ROOT / "models" / "gguf" / "cipher-9b-v2-1-Q4_K_M.gguf"),
        str(ROOT / "models" / "gguf" / "cipher-9b-v2-1-Q5_K_M.gguf"),
    ])
    ap.add_argument("--readme", default=str(ROOT / "publish" / "README.md"))
    ap.add_argument("--token", default=None)
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--clean", action="store_true",
                    help="delete repo files not belonging to this release")
    ap.add_argument("--commit", default="Upload Cipher-9B")
    args = ap.parse_args()

    token = resolve_token(args.token)
    if not token:
        raise SystemExit("No token: pass --token, set HF_TOKEN, or write .hf_token")

    api = HfApi(token=token)
    who = api.whoami()
    print("authenticated as", who.get("name"))

    url = api.create_repo(args.repo, repo_type="model", private=args.private,
                          exist_ok=True)
    print("repo", url)

    model_dir = Path(args.model_dir)
    if not model_dir.is_dir():
        raise SystemExit(f"model dir missing: {model_dir}")
    print("uploading model dir...")
    api.upload_folder(
        repo_id=args.repo,
        folder_path=str(model_dir),
        commit_message=args.commit,
        ignore_patterns=["*.gguf", "*.log", ".git*"],
    )

    if args.readme and Path(args.readme).is_file():
        print("uploading model card...")
        api.upload_file(
            repo_id=args.repo,
            path_or_fileobj=args.readme,
            path_in_repo="README.md",
            commit_message="Update model card",
        )

    for g in args.gguf:
        p = Path(g)
        if not p.is_file():
            print("skip missing gguf", p)
            continue
        print("uploading", p.name, f"({p.stat().st_size/1e9:.2f} GB)")
        api.upload_file(
            repo_id=args.repo,
            path_or_fileobj=str(p),
            path_in_repo=p.name,
            commit_message=f"Add {p.name}",
        )

    if args.clean:
        keep = {f.name for f in model_dir.iterdir() if f.is_file()}
        keep.add("README.md")
        keep.update(Path(g).name for g in args.gguf)
        kept_dirs = {".gitattributes", ".git"}
        existing = api.list_repo_files(args.repo, repo_type="model")
        stale = [f for f in existing if f not in keep and f not in kept_dirs]
        if stale:
            print("deleting superseded files:", stale)
            api.delete_files(repo_id=args.repo, delete_patterns=stale,
                             commit_message="Prune superseded files")
        else:
            print("nothing to prune")

    print("done ->", f"https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
