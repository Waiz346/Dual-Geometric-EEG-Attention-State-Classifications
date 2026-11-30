param(
    [ValidateSet('plan','run','smoke','aggregate')][string]$Action='plan',
    [string]$Device='cpu',
    [int]$Threads=4,
    [string]$PythonExecutable='',
    [switch]$Resume
)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$extraPaths = @($PSScriptRoot, "$PSScriptRoot\..\03_evaluation", "$PSScriptRoot\..\04_visualisation")
if (Test-Path -LiteralPath "$repoRoot\.experiment-deps") { $extraPaths = @("$repoRoot\.experiment-deps") + $extraPaths }
if (Test-Path -LiteralPath "$repoRoot\.experiment-gpu-deps") { $extraPaths = @("$repoRoot\.experiment-gpu-deps") + $extraPaths }
$env:PYTHONPATH = ($extraPaths -join ';')
$env:CUBLAS_WORKSPACE_CONFIG=':4096:8'
$env:OMP_NUM_THREADS="$Threads"
$env:MKL_NUM_THREADS="$Threads"
$env:OPENBLAS_NUM_THREADS="$Threads"
if (-not $PythonExecutable) {
    $candidates = @(
        (Join-Path $repoRoot '.venv\Scripts\python.exe'),
        (Join-Path $env:USERPROFILE '.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe')
    )
    foreach ($candidate in $candidates) {
        if (Test-Path -LiteralPath $candidate) {
            $PythonExecutable = $candidate
            break
        }
    }
    if (-not $PythonExecutable) {
        $PythonExecutable = 'python'
    }
}
$experimentArgs=@('loso_training_pipeline.py',"--$Action",'--device',$Device,'--threads',"$Threads")
if ($Resume) { $experimentArgs+='--resume' }
& $PythonExecutable @experimentArgs
if ($LASTEXITCODE -ne 0) { throw "Experiment exited with code $LASTEXITCODE" }
if ($Action -in @('run','aggregate')) {
    & $PythonExecutable "$PSScriptRoot\..\03_evaluation\objective_evaluation.py" --results "$repoRoot\training_results\primary" --output "$repoRoot\evaluation_results"
    if ($LASTEXITCODE -ne 0) { throw 'Objective report failed' }
}
