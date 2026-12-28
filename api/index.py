"""Vercel Python Serverless entrypoint exporting the FastAPI app."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.demo_app import app  # noqa: E402, F401
