param(
    [string]$OutputDirectory = "",
    [string]$PythonExecutable = "",
    [switch]$TestOnly
)
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $repoRoot "eda_outputs\signal"
}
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
$previousPythonPath = $env:PYTHONPATH
try {
    $extraPaths = @($PSScriptRoot, "$PSScriptRoot\..\05_tests")
    if (Test-Path -LiteralPath "$PSScriptRoot\.signal-analysis-deps") { $extraPaths = @("$PSScriptRoot\.signal-analysis-deps") + $extraPaths }
    if (Test-Path -LiteralPath "$repoRoot\.experiment-deps") { $extraPaths = @("$repoRoot\.experiment-deps") + $extraPaths }
    $env:PYTHONPATH = ($extraPaths -join ';')
    Push-Location $repoRoot
    try {
        if ($TestOnly) {
            & $PythonExecutable -m unittest discover -s "$PSScriptRoot\..\05_tests" -p test_signal_analysis.py -v
        } else {
            & $PythonExecutable "$PSScriptRoot\signal_analysis.py" --output $OutputDirectory
        }
        if ($LASTEXITCODE -ne 0) { throw "Signal analysis failed (exit $LASTEXITCODE)" }
    } finally { Pop-Location }
} finally { $env:PYTHONPATH = $previousPythonPath }
