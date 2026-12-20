#!/bin/bash
# Run a Python script with the repository root on PYTHONPATH.
export PYTHONPATH="$(cd "$(dirname "$0")/.." && pwd)${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python3}" "$@"
