#!/usr/bin/env bash
# The phase-0 offline check (package 0.6): a fresh clone of this repository, installed from
# the offline set and started, all inside the network jail. In one jail unit: git clone
# into a temp directory (the jail's own /tmp, gone when the unit stops), the clone's
# scripts/offline-install.sh with the set from this checkout's vendor/wheels/, then in the
# clone the first `python -m hugin ping`, `pytest -m smoke`, `pytest -m egress` and
# `pytest -m unit`, and a summary of the clone's call log. Stops at the first failure, with
# its exit status. Egress runs without the test that ingests into the graph store: a fresh
# clone has no store login, and the running store's password is not copied into it
# (D202; scripts/lib/fresh-install-egress.sh).
#
#   scripts/check-fresh-install.sh           # clones HEAD of this checkout
#   scripts/check-fresh-install.sh SOURCE    # clones another repository, given as a path
#
# Needs the jailed model router (deploy/devbox/README.md) and the set
# (scripts/build-offline-set.sh); the checkout it runs from needs its own app/backend/.venv
# and vendor/wheels/ (the jail's file-system tests inspect that checkout). SOURCE must be reachable inside the jail, so not under
# /tmp, /run or /home, and not beside this checkout (the jail shows the checkout alone in its
# parent directory; user decision D133).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"

fail() { echo "${0##*/}: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }

if [[ "${1:-}" != --in-jail ]]; then
  source="$(cd "${1:-$repo}" && pwd)"
  exec "$repo/deploy/devbox/hugin-jail" bash "$here/${0##*/}" --in-jail "$source"
fi
source="$2"

# The app checks this itself at startup, but the clone and the install run before it.
interfaces="$(awk -F: 'NR > 2 { gsub(/ /, "", $1); printf "%s ", $1 }' /proc/self/net/dev)"
[[ "$interfaces" == "lo " ]] || fail "not in the network jail, interfaces: $interfaces"

work="$(mktemp -d)"
clone="$work/hugin-munin"
step "git clone $source"
# With no identity configured (the jail hides ~/.gitconfig), git looks up the host's own
# name for the reflog entry: a DNS query. A fixed identity needs none.
git -c user.name=hugin-check -c user.email=hugin-check@localhost \
  clone --quiet "$source" "$clone"
git -C "$clone" log -1 --format='%h %s'

step "offline install"
"$clone/scripts/offline-install.sh" "$repo/vendor/wheels"

cd "$clone/app/backend"
export PATH="$PWD/.venv/bin:/usr/local/bin:/usr/bin:/bin"

step "first start: python -m hugin ping"
python -m hugin ping
step "pytest -m smoke"
pytest -q -m smoke
step "pytest -m egress (without the tests that need the graph store, D202)"
# shellcheck source=lib/fresh-install-egress.sh
source "$here/lib/fresh-install-egress.sh"
run_egress_stage
# unit last: its fake model servers leave dead sockets under /tmp, which the egress check
# for sockets in reach would count. Each pytest run through hugin-jail has its own /tmp.
step "pytest -m unit"
pytest -q -m unit

step "the clone's call log"
python - <<'EOF'
from collections import Counter
from datetime import date

from hugin.calllog import JsonlCallLog
from hugin.core.config import Settings

directory = Settings().calllog_dir
log = JsonlCallLog(directory)
calls = [
    call
    for path in sorted(directory.glob("*.jsonl"))
    for call in log.read(date.fromisoformat(path.stem))
]
statuses = Counter(call.outcome.status if call.outcome else "no outcome" for call in calls)
endpoints = sorted({call.request.endpoint for call in calls})
print(f"{directory}: {len(calls)} calls, {dict(statuses)}, endpoints {endpoints}")
EOF
