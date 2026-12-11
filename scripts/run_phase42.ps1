param(
    [switch]$Execute,
    [switch]$Resume,
    [string]$TrainPackage,
    [string]$PackageSha256,
    [string]$RunId
)

$ErrorActionPreference = 'Stop'
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$Python = Join-Path $RepoRoot '.venv\Scripts\python.exe'
$ColabResultsRoot = Join-Path $RepoRoot 'results\phase4_2_colab\runs'

$c = Get-PSDrive -Name C
$d = Get-PSDrive -Name D
$cFreeGb = [math]::Round($c.Free / 1GB, 2)
$dFreeGb = [math]::Round($d.Free / 1GB, 2)
Write-Host "Espace disponible — C: $cFreeGb Go; D: $dFreeGb Go"
if ($cFreeGb -lt 2) { throw 'Arrêt Phase 4.2 : C: doit avoir au moins 2 Go libres.' }
if ($dFreeGb -lt 5) { throw 'Arrêt Phase 4.2 : D: doit avoir au moins 5 Go libres.' }
if (-not (Test-Path -LiteralPath $Python)) { throw "Interpréteur projet introuvable : $Python" }

if (-not $Execute) {
    Write-Host 'Précontrôle réussi. Aucune expérience lancée. Ajoutez -Execute après autorisation explicite.'
    return
}
if (-not $TrainPackage -or -not $PackageSha256 -or -not $RunId) {
    throw 'Fournissez -TrainPackage, -PackageSha256 et -RunId.'
}
if ($RunId -notmatch '^[A-Za-z0-9_-]{1,64}$') { throw 'RunId invalide.' }
if (-not (Test-Path -LiteralPath $TrainPackage -PathType Leaf)) { throw "Paquet train-only introuvable : $TrainPackage" }
if (-not (Test-Path -LiteralPath $PackageSha256 -PathType Leaf)) { throw "Checksum du paquet introuvable : $PackageSha256" }

$RunDir = Join-Path $ColabResultsRoot $RunId
if ((Test-Path -LiteralPath $RunDir) -and -not $Resume) {
    throw "Le run existe déjà; choisissez un nouvel identifiant ou utilisez -Resume après vérification : $RunDir"
}
if (-not (Test-Path -LiteralPath $RunDir) -and $Resume) {
    throw "Impossible de reprendre : le run n'existe pas : $RunDir"
}
$RuntimeDir = Join-Path $RunDir 'runtime'
$ExtractionDir = Join-Path $RuntimeDir 'training_images'

New-Item -ItemType Directory -Force -Path $RuntimeDir | Out-Null
$env:TEMP = Join-Path $RuntimeDir 'tmp'
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:JOBLIB_TEMP_FOLDER = Join-Path $RuntimeDir 'joblib_tmp'
$env:PYTHONPYCACHEPREFIX = Join-Path $RuntimeDir 'pycache'
$env:MPLCONFIGDIR = Join-Path $RuntimeDir 'mplconfig'
$env:XDG_CACHE_HOME = Join-Path $RuntimeDir 'cache'
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
$env:VECLIB_MAXIMUM_THREADS = '1'
$env:PYTHONPATH = $RepoRoot

$Arguments = @(
    '-B', '-m', 'src.experiments.phase42_runner', '--execute-phase42',
    '--train-package', (Resolve-Path -LiteralPath $TrainPackage).Path,
    '--package-sha256', (Resolve-Path -LiteralPath $PackageSha256).Path,
    '--extraction-dir', $ExtractionDir,
    '--run-dir', $RunDir,
    '--runtime-dir', $RuntimeDir
)
if ($Resume) { $Arguments += '--resume' }

Push-Location $RepoRoot
try {
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Le runner Phase 4.2 s'est terminé avec le code $LASTEXITCODE." }
}
finally {
    Pop-Location
}
