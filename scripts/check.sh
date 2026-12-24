#!/bin/sh
set -eu
ruff check --select F401,F811,F821,F841 agent_stonks ml_lab simlab scripts tests ./*.py
python -m pytest "$@"
