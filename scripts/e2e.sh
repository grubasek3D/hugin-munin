#!/usr/bin/env bash
# The explorer's end-to-end tests (step PW1, user decision D112): Playwright drives the built
# page in its own headless Chromium (vendor/ms-playwright/, scripts/fetch-playwright.sh)
# against the explorer API serving a stored retrieval run, all inside the app's network
# jail, where only loopback exists.
#
#   scripts/e2e.sh RUN_ID
#   scripts/e2e.sh RUN_ID -g keyboard   # extra arguments: playwright test
#
# RUN_ID: the retrieval run named in testdata/retrieval/explorer-run.txt (the one place).
#
# Steps: type-check the tests (Playwright runs them without checking), build the page
# (scripts/fe npm run build), then one jail unit (deploy/devbox/hugin-jail) that starts the
# API on the jail's loopback, runs the tests and stops the API (scripts/lib/e2e-in-jail.sh).
# Everything the run writes is in var/e2e/<UTC time>/: the type check's, the build's and the
# API's logs, results.json, and for a failed test only its trace and screenshot (results/;
# user decision 11 of 2026-12-12: a passing test leaves no picture of the page, which shows
# case text; e2e/playwright.config.ts). The API needs the database stack up (its freshness
# check lists the store's ready indexes once); it calls no model.
# Nothing is left running: hugin-jail stops its unit when it exits, and this script fails
# when a hugin-* unit is still loaded afterwards. The exit status is the tests'.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
me="${0##*/}"

(($# >= 1)) || { echo "usage: $me RUN_ID [PLAYWRIGHT ARGS...]" >&2; exit 64; }
run="$1"
shift
[[ "$run" =~ ^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$ ]] || { echo "$me: not a run id: $run" >&2; exit 64; }

# var/ is closed to others, as the app's stores are (hugin-jail makes it the same way).
# shellcheck source=lib/private-var.sh
source "$here/lib/private-var.sh"
private_var "$repo" || exit 1
mkdir -p "$repo/var/e2e"
run_dir="$repo/var/e2e/$(date -u +%Y%m%dT%H%M%SZ)"
mkdir "$run_dir"
echo "$me: run $run, results in ${run_dir#"$repo"/}" >&2

if ! "$here/fe" node_modules/.bin/tsc -p e2e/tsconfig.json >"$run_dir/tsc.log" 2>&1; then
  cat "$run_dir/tsc.log" >&2
  echo "$me: the tests do not type-check (${run_dir#"$repo"/}/tsc.log)" >&2
  exit 1
fi
if ! "$here/fe" npm run build >"$run_dir/build.log" 2>&1; then
  tail -n 20 "$run_dir/build.log" >&2
  echo "$me: the build failed (${run_dir#"$repo"/}/build.log)" >&2
  exit 1
fi

status=0
"$repo/deploy/devbox/hugin-jail" /bin/bash "$here/lib/e2e-in-jail.sh" "$run" "$run_dir" "$@" \
  || status=$?

left="$(systemctl --user list-units --all --no-legend --plain 'hugin-*' | awk '{ print $1 }')"
if [[ -n "$left" ]]; then
  echo "$me: units left running: $left" >&2
  ((status != 0)) || status=1
fi
echo "$me: exit $status, results in ${run_dir#"$repo"/}" >&2
exit "$status"
