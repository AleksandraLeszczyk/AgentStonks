#!/bin/sh
set -eu
ruff check --select F821 agent_stonks ml_lab simlab scripts tests ./*.py
python -m pytest "$@"
