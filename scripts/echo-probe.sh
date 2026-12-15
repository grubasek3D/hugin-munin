#!/usr/bin/env bash
# The value echo measure (research note B4, question 2; ingest-v1 build step 10), in
# the app's jail, through the provider contract and the call log:
#
#   scripts/echo-probe.sh --limit 2      # a short first run: 2 facts per grid source
#   scripts/echo-probe.sh                # every key fact that cites a grid source of case 1
#
# Other arguments go to python -m hugin.eval.echo (--case ID, --model ID). One model call
# per grid source of the case (five for case 1). Report: var/echo/<case>/<run>.json, ids
# and counts only. Exit 0 measured, 1 a source failed or the run stopped, 2 configuration.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../app/backend"
exec ../../deploy/devbox/hugin-jail python -m hugin.eval.echo "$@"
