#!/usr/bin/env bash
# The model sanity suite (marker smoke, tests/test_model_sanity.py) in the app's jail, on the
# active registry entry of config/models.offline.toml, through the jailed router's socket:
#
#   scripts/model-smoke.sh               # the whole suite
#   scripts/model-smoke.sh -k injected   # one test; any pytest argument goes through
#
# The suite writes its calls to a temporary call log per test. It prints each test's
# numbers (ids and counts, no case text) with -rP; they are on by default here.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../app/backend"
exec ../../deploy/devbox/hugin-jail .venv/bin/pytest -m smoke -rP \
  tests/test_model_sanity.py "$@"
