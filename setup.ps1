<#
.SYNOPSIS
    Create the Python environments of the reproduction package on Windows (no WSL).
.DESCRIPTION
    Each mode creates one virtual environment from an exactly pinned requirement file:
      analysis  .venv-analysis  Python 3.11.16  values, tables, datasets, figures, PyMOL renders, survey, downloads
      md        .venv-md        Python 3.10.19  model preparation (OpenMM), Lennard-Jones setup of the relaxations
      gpu       .venv-gpu       Python 3.11.15  quantum-mechanical calculations on an NVIDIA GPU (PySCF 2.14.0 + GPU4PySCF 1.7.6, compiled here)
      cpu       .venv-cpu       Python 3.10.19  quantum-mechanical calculations on the CPU (PySCF 2.14.0, compiled here)
      all       analysis, md and gpu
    If no suitable Python is found, a pinned uv (0.13.7) is downloaded into .bootstrap\ and installs the pinned interpreter there.
    The gpu and cpu modes compile PySCF with MinGW-w64 (gcc, g++, cmake, ninja on PATH, or RYR_MINGW); the gpu mode also needs the
    CUDA 12.0 toolkit (CUDA_PATH) and Visual Studio 2019 Build Tools; see README.md.  RYR_PYSCF_BUILD_DIR and RYR_GPU4PYSCF_BUILD_DIR move
    the build trees (about 1 GB each) off the system drive.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File setup.ps1 analysis
#>
[CmdletBinding()]
param(
    [ValidateSet('analysis', 'md', 'cpu', 'gpu', 'all')]
    [string]$Mode = 'analysis'
)

$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot

if ($Mode -eq 'all') {
    foreach ($m in @('analysis', 'md', 'gpu')) {
        & powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $PSScriptRoot 'setup.ps1') $m
        if ($LASTEXITCODE -ne 0) { throw "setup.ps1 $m failed" }
    }
    exit 0
}

$spec = @{
    analysis = @('.venv-analysis', 'requirements\analysis.txt', '3.11.16', $false)
    md       = @('.venv-md', 'requirements\md.txt', '3.10.19', $true)
    gpu      = @('.venv-gpu', 'requirements\quantum-gpu-windows.txt', '3.11.15', $true)
    cpu      = @('.venv-cpu', 'requirements\quantum-cpu-windows.txt', '3.10.19', $true)
}[$Mode]
$environment, $requirements, $version, $editable = $spec
$minor = ($version -split '\.')[0..1] -join '.'
$environmentPython = Join-Path $PSScriptRoot "$environment\Scripts\python.exe"

function Invoke-Checked([string]$Executable, [string[]]$Arguments) {
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Command failed with exit code ${LASTEXITCODE}: $Executable $($Arguments -join ' ')"
    }
}

function Test-Python([string]$Executable) {
    $ErrorActionPreference = 'Continue'
    try {
        $found = & $Executable -c "import sys; print('%d.%d.%d' % sys.version_info[:3])" 2>$null
        return ($LASTEXITCODE -eq 0 -and $found -eq $version)
    }
    catch { return $false }
}

$python = $env:PYTHON
if (-not $python -or -not (Test-Python $python)) {
    $bootstrap = Join-Path $PSScriptRoot '.bootstrap'
    New-Item -ItemType Directory -Force -Path (Join-Path $bootstrap 'bin') | Out-Null
    $env:UV_PYTHON_INSTALL_DIR = Join-Path $bootstrap 'python'
    $env:UV_CACHE_DIR = Join-Path $bootstrap 'cache'
    $uv = Join-Path $bootstrap 'bin\uv.exe'
    if (-not (Test-Path -LiteralPath $uv)) {
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        $installer = Join-Path $bootstrap 'install-uv.ps1'
        Invoke-WebRequest -UseBasicParsing -Uri 'https://astral.sh/uv/0.13.7/install.ps1' -OutFile $installer
        $env:UV_UNMANAGED_INSTALL = Join-Path $bootstrap 'bin'
        Invoke-Checked 'powershell' @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $installer)
        Remove-Item Env:\UV_UNMANAGED_INSTALL
    }
    Invoke-Checked $uv @('python', 'install', $version)
    $found = @(& $uv python find --managed-python $version)
    if ($LASTEXITCODE -ne 0 -or $found.Count -eq 0) { throw "uv could not locate the managed Python $version" }
    $python = $found[0].Trim()
}

if (-not (Test-Path -LiteralPath $environmentPython)) {
    Invoke-Checked $python @('-m', 'venv', $environment)
}
if (-not (Test-Python $environmentPython)) {
    [Console]::Error.WriteLine("Existing environment $environment does not run Python $version; delete it and run setup.ps1 $Mode again.")
    exit 2
}

Invoke-Checked $environmentPython @('-m', 'pip', 'install', '--disable-pip-version-check', '-r', $requirements)
if ($editable) {
    Invoke-Checked $environmentPython @('-m', 'pip', 'install', '--disable-pip-version-check', '--no-deps', '-e', '.')
}
if ($Mode -eq 'cpu' -or $Mode -eq 'gpu') {
    $buildArguments = @('tools\build_pyscf_windows.py', '--environment', $environment)
    if ($env:RYR_PYSCF_BUILD_DIR) { $buildArguments += @('--build-dir', $env:RYR_PYSCF_BUILD_DIR) }
    Invoke-Checked $environmentPython $buildArguments
}
if ($Mode -eq 'gpu') {
    $gpuArguments = @('tools\build_gpu4pyscf_windows.py', '--environment', $environment)
    if ($env:RYR_GPU4PYSCF_BUILD_DIR) { $gpuArguments += @('--build-dir', $env:RYR_GPU4PYSCF_BUILD_DIR) }
    Invoke-Checked $environmentPython $gpuArguments
}
Invoke-Checked $environmentPython @('-m', 'pip', 'freeze', '--disable-pip-version-check') | Out-File -Encoding ascii (Join-Path $PSScriptRoot "$environment\installed.txt")
Write-Host "Environment ready: $environment (Python $version)"
