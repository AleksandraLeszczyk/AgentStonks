"""External inputs for optional notebook parity checks, resolved at collection."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("FINNOTEBOOKS_ROOT") or Path(__file__).resolve().parents[2] / "FinNotebooks").expanduser()
