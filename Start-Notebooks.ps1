param([switch]$Full, [switch]$NoLaunch)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $mode = if ($Full) { 'all' } else { 'analysis' }
    & powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\setup.ps1 $mode
    if ($LASTEXITCODE) { throw "Failed to prepare $mode" }
    $python = Join-Path $PSScriptRoot '.venv-analysis\Scripts\python.exe'
    & $python -m pip install --disable-pip-version-check -r requirements/analysis.txt -r requirements/notebooks.txt
    if ($LASTEXITCODE) { throw 'Notebook installation failed' }
    & $python -m pip check
    if ($LASTEXITCODE) { throw 'Dependency check failed' }
    & $python -m ipykernel install --sys-prefix --name ryr2 --display-name 'RyR2 (analysis)'
    if ($LASTEXITCODE) { throw 'Kernel installation failed' }
    & $python -m pip freeze | Out-File -Encoding ascii .venv-analysis\installed.txt
    if (!$NoLaunch) {
        $env:PYTHONUTF8 = '1'
        & $python -m jupyterlab --ServerApp.root_dir="$PSScriptRoot" notebooks/00_Setup/00_Setup.ipynb
    }
} finally { Pop-Location }
