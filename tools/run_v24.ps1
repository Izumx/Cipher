# Focused RLVR round (v2.4): baseline multi-v2 -> GRPO on continuation points -> Q5 -> eval.
# Waits for the GPU to be free (another project may be training), then runs unattended.
$ErrorActionPreference = "Continue"
$py = "C:\IzumxAI\_env\venv\Scripts\python.exe"
$root = "C:\IzumxAI"
$log = Join-Path $root "adapters\v24_run.log"
Set-Location $root
function Say($m) { $t = (Get-Date).ToString("HH:mm:ss"); "$t $m" | Tee-Object -FilePath $log -Append }

Say "waiting for GPU (need >= 10000 MiB free and no C:\1C-AI process)"
$deadline = (Get-Date).AddMinutes(90)
$free = 0
while ((Get-Date) -lt $deadline) {
    $raw = (nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) | Select-Object -First 1
    $free = [int]($raw -replace "[^0-9]", "")
    $other = Get-CimInstance Win32_Process |
        Where-Object { $_.CommandLine -and $_.CommandLine -match "1C-AI" -and $_.Name -match "python" }
    if ($free -ge 10000 -and -not $other) { break }
    Start-Sleep -Seconds 30
}
if ($free -lt 10000) { Say "GPU still busy ($free MiB free); aborting"; exit 1 }
Say "GPU free ($free MiB), no other training process"

$env:USE_HUB_KERNELS = "NO"
$env:PYTHONUNBUFFERED = "1"

# 1) baseline of the current model on the new 29-case strict continuation set
Say "baseline: v2.3 Q5 on multi v2"
& $py -X utf8 tools\eval_model.py --gguf models\gguf\cipher-9b-v2-3-Q5_K_M.gguf `
    --tag v2-3-multiv2 --skip-main *>> $log

# 2) GRPO on the continuation bank only (65 unique points)
Say "grpo: continuation bank"
& $py -X utf8 train\train_grpo.py --resume adapters\cipher-v2-3-init `
    --data data\grpo_continue.jsonl --epochs 3 --num-generations 4 `
    --max-completion 120 --lr 5e-6 --save-steps 200 --logging-steps 2 `
    --out adapters\cipher-grpo-v24 *> adapters\v24_grpo.log
if (-not (Test-Path "adapters\cipher-grpo-v24\adapter_model.safetensors")) {
    Say "GRPO produced no adapter; stopping"; exit 1
}

# 3) merge + Q5
Say "build Q5"
& $py -X utf8 tools\build_model.py --adapter adapters\cipher-grpo-v24 `
    --name cipher-grpo-v24 --quant Q5_K_M *>> $log

# 4) full eval (main + multi v2 + holdout)
Say "eval v2.4"
& $py -X utf8 tools\eval_model.py --gguf models\gguf\cipher-grpo-v24-Q5_K_M.gguf `
    --tag cipher-grpo-v24 --holdout *>> $log

Say "done"
