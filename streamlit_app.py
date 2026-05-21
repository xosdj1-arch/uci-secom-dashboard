"""
Streamlit Cloud entry point.

Deploy settings:
  Main file path: streamlit_app.py
  Requirements: requirements.txt
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.dashboard import run  # noqa: E402

run()
