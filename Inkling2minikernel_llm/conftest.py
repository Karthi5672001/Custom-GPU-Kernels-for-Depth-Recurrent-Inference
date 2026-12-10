"""Make this project's flat packages importable from any working directory.

The project uses top-level packages (``loop``, ``reference``, ``kernels``,
``tests``, ``benchmarks``) rooted at ``Inkling2minikernel_llm/``.  Putting
that directory first on ``sys.path`` makes the imports work whether pytest
is launched from here or from the repository root.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))
