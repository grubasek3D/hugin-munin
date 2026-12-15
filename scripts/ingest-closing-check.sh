#!/usr/bin/env bash
# The closing check of package 1.4 (design note tech/ingest-v1.md section 13), in the app's jail:
#
#   scripts/ingest-closing-check.sh      # case 1
#   scripts/ingest-closing-check.sh ../../testdata/cases/case-01
#
# Refuses when the case is in the store already and prints the commands that show and
# delete it (run them in the jail: deploy/devbox/hugin-jail python -m hugin case-delete
# case-01, then the same with --yes). Otherwise runs "python -m hugin ingest CASE_DIR", then
# "python -m hugin check-citations CASE_DIR", and prints the numbers per document from the
# run record as a table for the phase log. The case stays in the store (C5 and the explorer
# need it). The case directory is relative to app/backend. Exit 0 passed, 1 failed,
# 2 configuration.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$here/../app/backend"
exec ../../deploy/devbox/hugin-jail python -m hugin.ingest.closing "$@"
