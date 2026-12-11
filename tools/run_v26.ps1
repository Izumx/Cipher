# v2.6: second DPO round on the residual (post-v2.5) failures -> Q5 -> eval.
$ErrorActionPreference = "Continue"
$py = "C:\IzumxAI\_env\venv\Scripts\python.exe"
$root = "C:\IzumxAI"
$log = Join-Path $root "adapters\v26_run.log"
Set-Location $root
function Say($m) { $t = (Get-Date).ToString("HH:mm:ss"); "$t $m" | Tee-Object -FilePath $log -Append }

$pairs = (Get-Content data\dpo_ambiguous2.jsonl | Where-Object { $_.Trim() }).Count
Say "round-2 dpo pairs: $pairs"
if ($pairs -lt 40) { Say "not enough pairs; aborting"; exit 1 }

$raw = (nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1
$free = [int]($raw -replace "[^0-9]", "")
Say "GPU free: $free MiB"
if ($free -lt 10000) { Say "GPU busy; aborting"; exit 1 }

$env:USE_HUB_KERNELS = "NO"
$env:PYTHONUNBUFFERED = "1"

Say "dpo round 2: from cipher-dpo-amb"
& $py -X utf8 train\train_dpo.py --model models\v6-fp16 `
    --resume adapters\cipher-dpo-amb --data data\dpo_ambiguous2.jsonl `
    --epochs 3 --lr 3e-6 --beta 0.15 --max-length 1024 `
    --out adapters\cipher-dpo-amb2 *> adapters\v26_dpo.log
if (-not (Test-Path "adapters\cipher-dpo-amb2\adapter_model.safetensors")) {
    Say "DPO produced no adapter; stopping"; exit 1
}

Say "build Q5"
& $py -X utf8 tools\build_model.py --adapter adapters\cipher-dpo-amb2 `
    --name cipher-dpo-amb2 --quant Q5_K_M *>> $log
if (-not (Test-Path "models\gguf\cipher-dpo-amb2-Q5_K_M.gguf")) {
    Say "GGUF build failed; stopping"; exit 1
}

Say "eval v2.6"
& $py -X utf8 tools\eval_model.py --gguf models\gguf\cipher-dpo-amb2-Q5_K_M.gguf `
    --tag cipher-dpo-amb2 --holdout *>> $log

Say "done"
