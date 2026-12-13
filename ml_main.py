"""ML Lab entry point: `streamlit run ml_main.py`."""
import logging

from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
)

from ml_lab.app import build_ui

build_ui()
