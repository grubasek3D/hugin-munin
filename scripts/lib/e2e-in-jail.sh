#!/usr/bin/env bash
# The part of scripts/e2e.sh that runs inside the app's network jail
# (deploy/devbox/hugin-jail): the explorer API on the jail's own loopback, then Playwright's
# end-to-end tests against it, with Chromium in the same network namespace. The jail has
# only lo, so "no network" is a fact here, not a launch flag: neither the page nor the
# browser can reach anything but the API (and the bridges hugin-jail adds for the database
# and the graph store).
#
#   deploy/devbox/hugin-jail /bin/bash scripts/lib/e2e-in-jail.sh RUN_ID RUN_DIR [ARGS...]
#
# RUN_ID is the retrieval sheet's run the API serves (scripts/explorer-api.sh); RUN_DIR is
# a new directory under the checkout's var/, the one writable tree in the jail, where the
# API's log and everything Playwright writes go (e2e/playwright.config.ts). ARGS go to
# `playwright test` (a test file, -g PATTERN). The exit status is the tests'; 1 when the API
# does not start.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
me="e2e-in-jail"
# shellcheck source=frontend-env.sh
source "$here/frontend-env.sh"

# The jail's own loopback: no other process on the host sees this port, so it does not
# clash with an explorer served on the host's 54680 by scripts/explorer-api.sh.
PORT=54680
BASE_URL="http://127.0.0.1:$PORT"

fail() { echo "$me: $*" >&2; exit 1; }

(($# >= 2)) || { echo "usage: $me RUN_ID RUN_DIR [ARGS...]" >&2; exit 64; }
run="$1"
run_dir="$2"
shift 2
[[ -n "${JAIL_CHECKOUT:-}" ]] || fail "not in the jail: run scripts/e2e.sh"
[[ -d "$run_dir" && -w "$run_dir" ]] || fail "$run_dir is not a writable directory"
frontend_env || exit 1

# $HOME is an empty, read-only tmpfs in the jail, and the checkout is read-only outside
# var/: Chromium's profile, Node's and Playwright's caches go to the jail's own /tmp,
# which is gone when the unit stops.
export HOME=/tmp/e2e-home TMPDIR=/tmp
export XDG_CONFIG_HOME="$HOME/.config" XDG_CACHE_HOME="$HOME/.cache"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME"

# The API listens on the jail's loopback (HUGIN_BIND_HOST, HUGIN_BIND_PORT), not on a unix
# socket: the browser is in the same jail. It reads the case, the key and the stored run,
# checks that the run is fresh (one query to the store) and calls no model.
HUGIN_BIND_HOST=127.0.0.1 HUGIN_BIND_PORT="$PORT" \
  python -m hugin api --run "$run" >"$run_dir/api.log" 2>&1 &
api=$!
stop_api() {
  kill "$api" 2>/dev/null || true
  wait "$api" 2>/dev/null || true
}
trap stop_api EXIT

for _ in $(seq 150); do
  if ! kill -0 "$api" 2>/dev/null; then
    tail -n 5 "$run_dir/api.log" >&2
    fail "the API stopped before it answered (whole log: $run_dir/api.log)"
  fi
  curl -fsS -o /dev/null --max-time 1 "$BASE_URL/api/health" 2>/dev/null && break
  sleep 0.2
done
curl -fsS -o /dev/null --max-time 1 "$BASE_URL/api/health" \
  || fail "the API did not answer on $BASE_URL within 30 s ($run_dir/api.log)"

status=0
(
  cd "$FRONTEND_DIR"
  E2E_BASE_URL="$BASE_URL" E2E_RUN_DIR="$run_dir" \
    node_modules/.bin/playwright test --config e2e/playwright.config.ts "$@"
) || status=$?
exit "$status"
