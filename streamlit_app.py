"""Entry point for Streamlit Community Cloud.

Runs app/streamlit_app.py from the repo root so Community Cloud uses the root
requirements.txt (pip) instead of app/environment.yml (Snowflake conda env).
"""
import os
import runpy
import sys

APP_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "app")
sys.path.insert(0, APP_DIR)
runpy.run_path(os.path.join(APP_DIR, "streamlit_app.py"), run_name="__main__")
