# run_cascade.ps1 - live on-policy verified cascade (issue #2).
#
# Unlike run_cycle2.ps1 (all tiers x all prompts), this script runs the CASCADE
# path itself: start with turbo resident, generate, verify, and only on rejection
# kill the resident tier and load the next one. Every request records which tiers
# were actually attempted, their generation latency, the measured load times and
# the final quality. Use --Mock to exercise the pipeline without a GPU (NOT results).
#
# Usage:
#   powershell -File harness\run_cascade.ps1                       # live, held-out test split
#   powershell -File harness\run_cascade.ps1 -Split all            # all 180 prompts
#   powershell -File harness\run_cascade.ps1 -Mock -Limit 12       # dry run
param(
    [ValidateSet("test", "train", "all")][string]$Split = "test",
    [int]$EvalCtx = 2048,
    [int]$NPredict = 128,
    [int]$Timeout = 600,
    [int]$Limit = 0,
    [switch]$Mock,
    [ValidateSet("fewshot2", "fewshot", "raw")][string]$Framing = "fewshot",
    [ValidateSet("lenient", "strict")][string]$Match = "lenient",
    [string]$Out = ""
)
$ErrorActionPreference = "Continue"
$ROOT = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
Set-Location $ROOT
$suffix = $(if ($Mock) { "_smoke" } elseif ($Framing -ne "raw") { "_$Framing" } else { "" })
if (-not $Mock -and $Match -eq "strict") { $suffix += "_strict" }
if (-not $Out) {
    $Out = Join-Path $ROOT ("harness\cascade_onpolicy" + $suffix + ".jsonl")
}

Write-Output "[cascade] $(Get-Date -Format o) split=$Split mock=$Mock framing=$Framing match=$Match -> $Out"
$hargs = @("harness\run_cascade.py", "--split", $Split, "--out", $Out,
           "--eval-ctx", $EvalCtx, "--n-predict", $NPredict, "--timeout", $Timeout,
           "--framing", $Framing, "--match", $Match)
if ($Mock) { $hargs += "--mock" }
if ($Limit -gt 0) { $hargs += @("--limit", $Limit) }
python @hargs
if ($LASTEXITCODE -ne 0) { Write-Output "[cascade] harness failed"; exit 1 }

$scores = "scoring\scores_v2.jsonl"
$oracle = "harness\oracle_v2.jsonl"
if (-not $Mock -and $Match -eq "strict") {
    if ($Framing -eq "fewshot2") {
        $scores = "scoring\scores_v2_fewshot2.jsonl"
        $oracle = "harness\oracle_v2_fewshot2.jsonl"
    } elseif ($Framing -eq "fewshot") {
        $scores = "scoring\scores_v2_fewshot.jsonl"
        $oracle = "harness\oracle_v2_fewshot.jsonl"
    }
}

python "analysis\report_cascade.py" --onpolicy $Out --scores $scores --oracle $oracle `
    --out (Join-Path $ROOT "analysis\cascade_report$suffix.md") `
    --json (Join-Path $ROOT "analysis\cascade_results$suffix.json")
if ($LASTEXITCODE -ne 0) { Write-Output "[cascade] report failed"; exit 1 }
Write-Output "[cascade] done $(Get-Date -Format o)"
