param(
    [ValidateSet('plan','check','test','run')][string]$Action='plan',
    [string]$OutputDirectory='',
    [string]$DataDirectory='',
    [string]$PythonExecutable=''
)
$ErrorActionPreference='Stop'
if (-not $PythonExecutable) {
    $repoRootCheck = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $candidates = @(
        (Join-Path $repoRootCheck '.venv\Scripts\python.exe'),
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
$previousPythonPath=$env:PYTHONPATH
try {
    $repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
    $extraPaths = @($PSScriptRoot, "$PSScriptRoot\..\05_tests")
    if (Test-Path -LiteralPath "$repoRoot\.experiment-deps") { $extraPaths = @("$repoRoot\.experiment-deps") + $extraPaths }
    $env:PYTHONPATH = ($extraPaths -join ';')
    if (-not $DataDirectory -and (Test-Path -LiteralPath "$repoRoot\EEG Data")) {
        $DataDirectory = "$repoRoot\EEG Data"
    }
    if (-not $OutputDirectory) {
        $OutputDirectory = if ($Action -eq 'check') { "$repoRoot\eda_outputs_check" } else { "$repoRoot\eda_outputs" }
    }
    Push-Location -LiteralPath $PSScriptRoot
    try {
        if ($Action -eq 'test') {
            & $PythonExecutable -m unittest discover -s "$PSScriptRoot\..\05_tests" -p 'test_*eda*.py' -v
            if ($LASTEXITCODE -ne 0) { throw 'Chapter 3 EDA checks failed' }
            & $PythonExecutable -m unittest discover -s "$PSScriptRoot\..\05_tests" -p 'test_signal_analysis.py' -v
        } else {
            $edaArguments=@('eda_pipeline.py',"--$Action")
            if ($OutputDirectory) { $edaArguments+=@('--output',$OutputDirectory) }
            if ($DataDirectory) { $edaArguments+=@('--data-dir',$DataDirectory) }
            & $PythonExecutable @edaArguments
        }
        if ($LASTEXITCODE -ne 0) { throw "EDA command failed (exit $LASTEXITCODE)" }
    } finally { Pop-Location }
} finally { $env:PYTHONPATH=$previousPythonPath }
