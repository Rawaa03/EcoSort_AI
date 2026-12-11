param(
    [switch]$Tests,
    [switch]$Smoke,
    [switch]$Evaluate
)

$ErrorActionPreference = 'Stop'
$selectedModes = @([bool]$Tests, [bool]$Smoke, [bool]$Evaluate).Where({ $_ }).Count
if ($selectedModes -gt 1) { throw 'Choose only one of -Tests, -Smoke, or -Evaluate.' }

$projectRoot = Split-Path -Parent $PSScriptRoot
$phase5Root = Join-Path $projectRoot 'results\phase5'
$cDrive = Get-PSDrive -Name C
$dDrive = Get-PSDrive -Name D
if ($cDrive.Free -lt 2GB) { throw "C: has less than 2 GB free; Phase 5 stopped before creating files or starting Python." }
if ($dDrive.Free -lt 5GB) { throw "D: has less than 5 GB free; Phase 5 stopped before creating files or starting Python." }

$storagePaths = @('tmp','joblib_tmp','pycache','mplconfig','cache') | ForEach-Object {
    Join-Path $phase5Root $_
}
New-Item -ItemType Directory -Force -Path $storagePaths | Out-Null
$env:TEMP = Join-Path $phase5Root 'tmp'
$env:TMP = Join-Path $phase5Root 'tmp'
$env:TMPDIR = Join-Path $phase5Root 'tmp'
$env:JOBLIB_TEMP_FOLDER = Join-Path $phase5Root 'joblib_tmp'
$env:PYTHONPYCACHEPREFIX = Join-Path $phase5Root 'pycache'
$env:MPLCONFIGDIR = Join-Path $phase5Root 'mplconfig'
$env:XDG_CACHE_HOME = Join-Path $phase5Root 'cache'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'

Push-Location $projectRoot
try {
    $python = Join-Path $projectRoot '.venv\Scripts\python.exe'
    if ($Tests) {
        & $python -B -m unittest discover -s tests -v
    } elseif ($Smoke) {
        & $python -B -m src.experiments.final_evaluation --smoke
    } else {
        & $python -B -m src.experiments.final_evaluation --evaluate
    }
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} finally {
    Pop-Location
}
