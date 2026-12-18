# Sourced by the setup scripts: pick a Python 3.13 interpreter (override with PYTHON=/path/to/python3.13).
PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for c in python3.13 python3; do
    if command -v "$c" >/dev/null 2>&1 && "$c" -c 'import sys; sys.exit(0 if sys.version_info[:2] == (3, 13) else 1)' 2>/dev/null; then PY=$c; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "Python 3.13 not found. Install it (e.g. 'brew install python@3.13') or set PYTHON=/path/to/python3.13."
  exit 1
fi
