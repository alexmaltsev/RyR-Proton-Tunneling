<#
.SYNOPSIS
    Full recomputation of every result of the paper, followed by the comparison with the reference.
.DESCRIPTION
    Creates the environments (setup.ps1 analysis, md, gpu), runs every stage of repro.py in order and writes
    RESULTS\verify_report.md. The 15 stages and verification took 27 h 12 min with the environments installed
    and the 60 structures cached (RTX A6000, eight CPU threads, 21-23 December 2026). See docs/Reproducibility.md
    for stage timings and the 7UA3 verification criteria. Every stage is checkpointed. Run the script again after
    an interruption to continue where it stopped.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File run_full.ps1 -Results E:\ryr2-full -Threads 8
#>
[CmdletBinding()]
param(
    [string]$Results = 'results',
    [int]$Threads = 8
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
foreach ($mode in @('analysis', 'md', 'gpu')) {
    if (-not (Test-Path -LiteralPath ".venv-$mode\installed.txt")) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'setup.ps1') $mode
        if ($LASTEXITCODE -ne 0) { throw "setup.ps1 $mode failed" }
    }
}
$python = Join-Path $PSScriptRoot '.venv-analysis\Scripts\python.exe'
& $python repro.py run all --results $Results --threads $Threads
if ($LASTEXITCODE -ne 0) { throw "repro.py run all failed; see the logs in $Results\logs" }
& $python repro.py verify --results $Results
exit $LASTEXITCODE
