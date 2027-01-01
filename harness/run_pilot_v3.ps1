# run_pilot_v3.ps1 - live pilot collection for eval v3 (45 items, issue #3).
# One tier resident at a time at the primary few-shot operating point:
# -c 2048 -b 256 -ub 256 -t 4 -tb 4 -np 1, temperature 0, n_predict 128.
# Per tier: bring up -> run the 45 pilot prompts -> kill the tier.
# Afterwards: merge, score (strict), and run the calibration report.
#
# Usage:
#   powershell -File harness/run_pilot_v3.ps1                 # all three tiers
#   powershell -File harness/run_pilot_v3.ps1 -Tiers turbo    # subset
param(
    [string[]]$Tiers = @("turbo", "vector", "ultra"),
    [int]$EvalCtx = 2048,
    [int]$NPredict = 128
)
$ErrorActionPreference = "Continue"
$ROOT = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$PROMPTS = Join-Path $ROOT "eval_prompts\prompts_v3_pilot.jsonl"
Set-Location $ROOT

if (-not (Test-Path $PROMPTS)) {
    Write-Output "[pilot] building pilot prompt set"
    python "eval_prompts\build_prompts_v3_pilot.py" --out $PROMPTS
    if ($LASTEXITCODE -ne 0) { Write-Output "[pilot] prompt build failed"; exit 1 }
}

foreach ($tier in $Tiers) {
    $timeout = if ($tier -eq "turbo") { 300 } else { 600 }
    $out = Join-Path $ROOT "harness\oracle_v3pilot_$tier.jsonl"
    Write-Output "[pilot] === $tier === $(Get-Date -Format o)"
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "bringup.ps1") -Tier $tier -EvalCtx $EvalCtx
    if ($LASTEXITCODE -ne 0) { Write-Output "[pilot] $tier bringup failed - skipping tier"; continue }
    python "harness\run_oracle.py" --prompts $PROMPTS --out $out --tiers $tier `
        --n-predict $NPredict --timeout $timeout --framing fewshot
    Write-Output "[pilot] $tier pass done -> $out"
    & powershell -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot "bringup.ps1") -Tier $tier -Kill
    Start-Sleep -Seconds 5
}

Write-Output "[pilot] merging tier passes"
python "harness\merge_tiers.py" --out (Join-Path $ROOT "harness\oracle_v3pilot.jsonl") `
    --tier turbo (Join-Path $ROOT "harness\oracle_v3pilot_turbo.jsonl") `
    --tier vector (Join-Path $ROOT "harness\oracle_v3pilot_vector.jsonl") `
    --tier ultra (Join-Path $ROOT "harness\oracle_v3pilot_ultra.jsonl")

Write-Output "[pilot] scoring (metric v2, strict) and calibrating"
python "scoring\score.py" --in (Join-Path $ROOT "harness\oracle_v3pilot.jsonl") `
    --out (Join-Path $ROOT "scoring\scores_v3pilot.jsonl") --metric v2 --match strict
python "analysis\pilot_calibration.py" --scores (Join-Path $ROOT "scoring\scores_v3pilot.jsonl") `
    --out (Join-Path $ROOT "analysis\pilot_calibration.md") --json (Join-Path $ROOT "analysis\pilot_calibration.json")
Write-Output "[pilot] done $(Get-Date -Format o)"
