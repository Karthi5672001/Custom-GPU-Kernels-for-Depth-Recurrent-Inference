#!/usr/bin/env pwsh
# One-command test run: loop-project suite (GPU venv if present) + baseline.
#
# Usage:
#   ./scripts/run_tests.ps1              # loop tests only (GPU venv if found)
#   ./scripts/run_tests.ps1 -Baseline    # also run the preserved baseline suite
#   ./scripts/run_tests.ps1 -Python <py> # explicit interpreter
param(
    [string]$Python = "",
    [switch]$Baseline
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
$RepoRoot = Split-Path -Parent $ProjectRoot

if (-not $Python) {
    $venvPython = "C:\Users\Karthi\triton-venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        $Python = $venvPython
    } else {
        $Python = "python"
    }
}

Write-Host "Using interpreter: $Python"
& $Python -m pytest $ProjectRoot -q
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

if ($Baseline) {
    $baselineDir = Join-Path $RepoRoot "fused_kernel\kernels\tests"
    if (Test-Path $baselineDir) {
        Write-Host "Running preserved baseline suite..."
        & $Python -m pytest $baselineDir -q
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } else {
        Write-Warning "Baseline suite not found at $baselineDir; skipping."
    }
}

Write-Host "All requested suites passed."
