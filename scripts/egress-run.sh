#!/usr/bin/env bash
# The egress suite in the app's jail, then the servers' logs on the host (security audit F3,
# user decision P8, 2026-11-14). The canary test scans the app's own places; the model
# router's journal and the store containers' logs are read here, on the host, because the
# jail hides the user bus and the docker socket.
#
#   scripts/egress-run.sh                        # pytest -m egress, the whole suite
#   scripts/egress-run.sh tests/test_canary.py   # one file; any pytest argument goes through
#
# Records the start time, runs pytest -m egress through deploy/devbox/hugin-jail (in
# app/backend), then counts the lines that hold a canary marker (HM-CANARY) in the router's
# journal and in each container's log since that time. The logs are read whether or not the
# suite passed. Prints counts only, never a log line: a match holds synthetic case text. The
# router's unit and the containers are named in deploy/devbox/server-logs.conf.
#
# Exit 0: the suite passed and every log is clean. 1: the suite failed or a log holds a
# marker. 2: a log could not be read, or the configuration is wrong (when there is no 1 to
# report).
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
conf="$repo/deploy/devbox/server-logs.conf"
MARKER=HM-CANARY
NAME='[A-Za-z0-9_.@-]+'

me="${0##*/}"
config_error() { echo "$me: $*" >&2; exit 2; }

router_unit=""
containers=""
[[ -r "$conf" ]] || config_error "$conf not found"
while IFS= read -r line || [[ -n "$line" ]]; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  [[ "$line" == *=* ]] || config_error "$conf: not a KEY=VALUE line"
  key="${line%%=*}"
  value="${line#*=}"
  case "$key" in
    ROUTER_UNIT)
      [[ "$value" =~ ^$NAME$ ]] || config_error "$conf: ROUTER_UNIT is not one unit name"
      router_unit="$value"
      ;;
    CONTAINERS)
      [[ "$value" =~ ^$NAME( $NAME)*$ ]] \
        || config_error "$conf: CONTAINERS is not a list of container names"
      containers="$value"
      ;;
    *) config_error "$conf: unknown key $key" ;;
  esac
done <"$conf"
[[ -n "$router_unit" ]] || config_error "$conf: ROUTER_UNIT is missing"
[[ -n "$containers" ]] || config_error "$conf: CONTAINERS is missing"

start="$(date +%s)"
since="$(date -u -d "@$start" +%Y-%m-%dT%H:%M:%SZ)"
echo "$me: the egress suite in the jail; the servers' logs are read from $since"

suite=0
(cd "$repo/app/backend" && "$repo/deploy/devbox/hugin-jail" .venv/bin/pytest -m egress "$@") \
  || suite=$?
# The router's last lines reach its journal a moment after the response.
sleep 1

# Marker lines and all lines of the log on stdin, as "MARKERS LINES".
scan() { awk -v marker="$MARKER" 'index($0, marker) { n++ } END { print n + 0, NR }'; }

markers=0
unread=0
report() {
  local counts="$2"
  echo "$1: ${counts% *} marker lines in ${counts#* } lines"
  # A log that was read but holds no line is a visible WARNING, not a failure: a store may
  # log nothing in a short run (the Neo4j container, 2026-11-17). A log that cannot be read
  # fails below, and the router's journal empty after model calls fails in its own check.
  ((${counts#* } > 0)) \
    || echo "$me: WARNING: $1 has no line since $since: read, but it could not show a marker"
  ((${counts% *} == 0)) || markers=1
}

state="$(systemctl --user show --property=LoadState --value -- "$router_unit" 2>/dev/null)" \
  || state=""
if [[ "$state" == loaded ]] \
  && counts="$(journalctl --user --unit="$router_unit" --since="@$start" --output=cat \
    --no-pager --quiet | scan)"; then
  report "router journal ($router_unit)" "$counts"
  # No line at all while the suite called the model (the call log grew since the start) is an
  # unread journal, not a clean one (security review L2, 2026-11-17): a vacuumed or
  # rate-limited journal, or a router that logs elsewhere. A run that calls no model may read 0.
  called="$(find "$repo/var/calllog" -name '*.jsonl' -newermt "@$start" -print -quit \
    2>/dev/null || true)"
  if ((${counts#* } == 0)) && [[ -n "$called" ]]; then
    echo "$me: the suite called the model, but $router_unit logged no line since $since" >&2
    unread=1
  fi
else
  echo "$me: cannot read the journal of $router_unit" >&2
  unread=1
fi

for container in $containers; do
  # Postgres logs to stderr: both streams are read.
  if counts="$(docker logs --since "$since" "$container" 2>&1 | scan)"; then
    report "container log ($container)" "$counts"
  else
    echo "$me: cannot read the log of container $container" >&2
    unread=1
  fi
done

status=0
if ((suite)); then
  echo "$me: FAILED: the egress suite (exit $suite)"
  status=1
fi
if ((markers)); then
  echo "$me: FAILED: a canary marker in a server's log since $since (counts above)"
  status=1
fi
if ((unread)); then
  echo "$me: FAILED: a server's log could not be read (above)"
  ((status)) || status=2
fi
((status)) || echo "$me: passed: the suite, and no marker in any server's log"
exit "$status"
