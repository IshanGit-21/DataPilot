"""Entry point for Streamlit Community Cloud: run `streamlit_app.py` from the repo root."""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
runpy.run_path(str(ROOT / "src" / "datapilot" / "app.py"), run_name="__main__")
