"""Vercel entry point for the hackathon demo API (Python backend project, root = this repo).

Vercel looks for `app` in app.py. The logic lives in `src/shiftlock/web.py`.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from shiftlock.web import app

__all__ = ["app"]
