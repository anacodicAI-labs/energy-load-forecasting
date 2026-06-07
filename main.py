#!/usr/bin/env python3
"""CUAD-STLF entry point."""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
if str(_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT / "src"))

from cuad.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
