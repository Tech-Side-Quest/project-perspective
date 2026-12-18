#!/usr/bin/env bash
# Run the test suites. Usage: ./scripts/run_tests.sh [unit|integration|frontend|e2e|v3|v4|all]  (default: unit + integration + frontend)
# e2e needs a running server (./scripts/start.sh) and Google Chrome; v3/v4 need ./scripts/setup_v3.sh / setup_v4.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
what=${1:-default}
[ -d tests/fixtures/synthetic/card_and_wall ] || .venv/bin/python scripts/generate_test_scenes.py
case "$what" in
  unit) .venv/bin/python -m pytest tests/unit -q ;;
  integration) .venv/bin/python -m pytest tests/integration -q ;;
  frontend) (cd frontend && npx vitest run) ;;
  e2e) .venv/bin/python -m pytest tests/e2e -q -s ;;
  v3) .venv-v3/bin/python -I -m pytest tests/v3 -q ;;
  v4) .venv-v4/bin/python -I -m pytest tests/v4 -q ;;
  all) .venv/bin/python -m pytest tests/unit tests/integration -q && (cd frontend && npx vitest run) && .venv/bin/python -m pytest tests/e2e -q -s ;;
  *) .venv/bin/python -m pytest tests/unit tests/integration -q && (cd frontend && npx vitest run) ;;
esac
