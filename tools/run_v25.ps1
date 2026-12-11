# v2.5: DPO on real "summary instead of continue" rollouts -> Q5 -> full eval.
# Run after data/make_dpo_ambiguous.py has produced data/dpo_ambiguous.jsonl.
$ErrorActionPreference = "Continue"
$py = "C:\IzumxAI\_env\venv\Scripts\python.exe"
$root = "C:\IzumxAI"
$log = Join-Path $root "adapters\v25_run.log"
Set-Location $root
function Say($m) { $t = (Get-Date).ToString("HH:mm:ss"); "$t $m" | Tee-Object -FilePath $log -Append }

$pairs = (Get-Content data\dpo_continue_mix.jsonl | Where-Object { $_.Trim() }).Count
Say "dpo pairs: $pairs"
if ($pairs -lt 40) { Say "not enough pairs; aborting"; exit 1 }

$raw = (nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1
$free = [int]($raw -replace "[^0-9]", "")
Say "GPU free: $free MiB"
if ($free -lt 10000) { Say "GPU busy; aborting"; exit 1 }

$env:USE_HUB_KERNELS = "NO"
$env:PYTHONUNBUFFERED = "1"

Say "dpo: from cipher-grpo-v24"
& $py -X utf8 train\train_dpo.py --model models\v6-fp16 `
    --resume adapters\cipher-grpo-v24 --data data\dpo_continue_mix.jsonl `
    --epochs 2 --lr 5e-6 --beta 0.1 --max-length 1024 `
    --out adapters\cipher-dpo-amb *> adapters\v25_dpo.log
if (-not (Test-Path "adapters\cipher-dpo-amb\adapter_model.safetensors")) {
    Say "DPO produced no adapter; stopping"; exit 1
}

Say "build Q5"
& $py -X utf8 tools\build_model.py --adapter adapters\cipher-dpo-amb `
    --name cipher-dpo-amb --quant Q5_K_M *>> $log
if (-not (Test-Path "models\gguf\cipher-dpo-amb-Q5_K_M.gguf")) {
    Say "GGUF build failed; stopping"; exit 1
}

Say "eval v2.5 (main + multi v2 + holdout)"
& $py -X utf8 tools\eval_model.py --gguf models\gguf\cipher-dpo-amb-Q5_K_M.gguf `
    --tag cipher-dpo-amb --holdout *>> $log

Say "done"
