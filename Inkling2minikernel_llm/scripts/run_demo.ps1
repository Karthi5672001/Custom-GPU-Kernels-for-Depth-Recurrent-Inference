# One-click demo launcher (Windows PowerShell).
# Usage:  .\scripts\run_demo.ps1 --prompt "Hello" --max-new-tokens 32
# Extra args are passed through to demo_generate.py.
$ErrorActionPreference = "Stop"

$pkgDir = Split-Path -Parent $PSScriptRoot
$venvPy = "C:\Users\Karthi\triton-venv\Scripts\python.exe"
$defaultGguf = "K:\LM Studio\lmstudio-community\Inkling-2-Mini-GGUF\Inkling-2-Mini-Q8_0.gguf"

if (-not $env:INKLING_GGUF_PATH) {
    if (Test-Path $defaultGguf) {
        $env:INKLING_GGUF_PATH = $defaultGguf
    } else {
        throw "Set INKLING_GGUF_PATH to the Q8_0 GGUF checkpoint first."
    }
}
if (-not (Test-Path $venvPy)) {
    throw "GPU venv not found at $venvPy (expected torch/triton environment)."
}

Push-Location $pkgDir
try {
    & $venvPy scripts/demo_generate.py @args
} finally {
    Pop-Location
}
