#!/bin/sh
set -eu
here=$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)
python -B "$here/run_all.py" --out "${1:-$here/../verification_outputs}"
