#!/usr/bin/env bash
# One-command test run: loop-project suite (+ preserved baseline with --baseline).
#
# Usage:
#   ./scripts/run_tests.sh [--baseline] [python-interpreter]
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
REPO_ROOT="$(dirname "$PROJECT_ROOT")"
PYTHON="${2:-python}"
if [[ -x "C:/Users/Karthi/triton-venv/Scripts/python.exe" ]]; then
  PYTHON="C:/Users/Karthi/triton-venv/Scripts/python.exe"
fi

echo "Using interpreter: $PYTHON"
"$PYTHON" -m pytest "$PROJECT_ROOT" -q

if [[ "${1:-}" == "--baseline" ]]; then
  if [[ -d "$REPO_ROOT/fused_kernel/kernels/tests" ]]; then
    echo "Running preserved baseline suite..."
    "$PYTHON" -m pytest "$REPO_ROOT/fused_kernel/kernels/tests" -q
  else
    echo "warning: baseline suite not found; skipping." >&2
  fi
fi

echo "All requested suites passed."
