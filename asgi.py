"""Pintu masuk ASGI untuk Vercel. Di lokal tetap: streamlit run project_app.py"""
import os
from pathlib import Path

# project_app.py memakai path relatif (assets/, .streamlit/)
os.chdir(Path(__file__).resolve().parent)

from streamlit.starlette import App  # noqa: E402

app = App("project_app.py")
