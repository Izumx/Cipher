# v2.7: DPO round 1 from the v2.3 RFT base instead of v2.4 GRPO.
# Goal: keep the holdout continuation gain without inheriting v2.4's malformed
# JSON on "read package.json".
$ErrorActionPreference = "Continue"
$py = "C:\IzumxAI\_env\venv\Scripts\python.exe"
$root = "C:\IzumxAI"
$log = Join-Path $root "adapters\v27_run.log"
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

Say "dpo: from cipher-v2-3 (RFT base)"
& $py -X utf8 train\train_dpo.py --model models\v6-fp16 `
    --resume adapters\cipher-v2-3 --data data\dpo_continue_mix.jsonl `
    --epochs 2 --lr 5e-6 --beta 0.1 --max-length 1024 `
    --out adapters\cipher-dpo-v23 *> adapters\v27_dpo.log
if (-not (Test-Path "adapters\cipher-dpo-v23\adapter_model.safetensors")) {
    Say "DPO produced no adapter; stopping"; exit 1
}

Say "build Q5"
& $py -X utf8 tools\build_model.py --adapter adapters\cipher-dpo-v23 `
    --name cipher-dpo-v23 --quant Q5_K_M *>> $log
if (-not (Test-Path "models\gguf\cipher-dpo-v23-Q5_K_M.gguf")) {
    Say "GGUF build failed; stopping"; exit 1
}

Say "eval v2.7"
& $py -X utf8 tools\eval_model.py --gguf models\gguf\cipher-dpo-v23-Q5_K_M.gguf `
    --tag cipher-dpo-v23 --holdout *>> $log

Say "done"
