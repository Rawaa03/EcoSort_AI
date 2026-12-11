param(
    [switch]$Smoke,
    [switch]$Tests
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$phase4Root = Join-Path $projectRoot 'results\phase4'

$drives = Get-PSDrive -Name C,D
$cFree = ($drives | Where-Object Name -eq 'C').Free
$dFree = ($drives | Where-Object Name -eq 'D').Free
if ($cFree -lt 2GB) { throw "C: has less than 2 GB free; Phase 4 stopped before starting Python." }
if ($dFree -lt 5GB) { throw "D: has less than 5 GB free; Phase 4 stopped before starting Python." }

$storagePaths = @(
    (Join-Path $phase4Root 'tmp'),
    (Join-Path $phase4Root 'joblib_tmp'),
    (Join-Path $phase4Root 'pycache'),
    (Join-Path $phase4Root 'mplconfig'),
    (Join-Path $phase4Root 'cache'),
    (Join-Path $phase4Root 'pip_cache')
)
New-Item -ItemType Directory -Force -Path $storagePaths | Out-Null

$env:TEMP = Join-Path $phase4Root 'tmp'
$env:TMP = Join-Path $phase4Root 'tmp'
$env:TMPDIR = Join-Path $phase4Root 'tmp'
$env:JOBLIB_TEMP_FOLDER = Join-Path $phase4Root 'joblib_tmp'
$env:PYTHONPYCACHEPREFIX = Join-Path $phase4Root 'pycache'
$env:MPLCONFIGDIR = Join-Path $phase4Root 'mplconfig'
$env:XDG_CACHE_HOME = Join-Path $phase4Root 'cache'
$env:PIP_CACHE_DIR = Join-Path $phase4Root 'pip_cache'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

Push-Location $projectRoot
try {
    $python = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if ($Tests) {
        & $python -m unittest discover -s tests -v
    } elseif ($Smoke) {
        & $python -m src.run_phase4_tuning --smoke
    } else {
        & $python -m src.run_phase4_tuning
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
