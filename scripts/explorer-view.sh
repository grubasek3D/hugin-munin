#!/usr/bin/env bash
# Look at the case explorer on devbox itself, in Brave (user decision D149, 2026-11-15): devbox
# has no SSH server, so the tunnel of D86 cannot work here.
#
#   scripts/explorer-view.sh RUN_ID                # Brave opens the page
#   scripts/explorer-view.sh RUN_ID --no-browser   # the API and the bridge only (tests)
#
# 1. Starts the explorer API as scripts/explorer-api.sh does: in the jail, behind the user's
#    unix socket $XDG_RUNTIME_DIR/hugin-api-54680.sock, mode 0600 (user decision D134). Its
#    output (method, path and status of each request, never case text) goes to a log that is
#    shown when the start fails, and is removed with the rest.
# 2. Opens a temporary TCP bridge on the host: socat from 127.0.0.1:54680 to that socket. The
#    socket is the one systemd made in the user's runtime directory, which the jail cannot
#    reach, so a jailed process cannot swap it for a link. WHILE THE BRIDGE IS OPEN, EVERY
#    LOCAL ACCOUNT AND PROCESS CAN REACH THE API, which has no login (D149: short and
#    supervised, with other local clients on the same machine). The API takes 127.0.0.1:54680 as host:
#    its trusted-host check compares the name, not the port.
# 3. Starts Brave (/usr/bin/brave-browser) on http://127.0.0.1:54680/ with a profile in a fresh
#    directory under $XDG_RUNTIME_DIR (memory, closed to others): no first run, no default-
#    browser check, no sync, no keyring, and off where a switch exists: background networking,
#    component updates, the Tor client's updater, crash reports, domain reliability reports,
#    hyperlink-auditing pings and the metrics upload. Brave's own usage ping and P3A have no
#    switch.
# 4. Stops when Brave is closed, on Enter in this terminal, or on Ctrl-C: Brave, the bridge
#    and the API stop, the profile is removed, and it checks that nothing listens on 54680 and
#    the API's socket is gone. Exit 0 then; 1 when something failed or was left.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
me="${0##*/}"
PORT=54680
BRAVE=/usr/bin/brave-browser
BRAVE_FLAGS=(
  --no-first-run
  --no-default-browser-check
  --disable-sync
  --password-store=basic
  --disable-background-networking
  --disable-component-update
  --disable-tor-client-updater-extension
  --disable-domain-reliability
  --disable-breakpad
  --no-pings
  --metrics-recording-only
  --disable-default-apps
  --disable-search-engine-choice-screen
  --new-window
)

usage() { echo "usage: $me RUN_ID [--no-browser]" >&2; exit 64; }
say() { echo "$me: $*" >&2; }
fail() { say "$*"; exit 1; }
listening() { ss -ltnH "sport = :$PORT"; }

(($# == 1 || $# == 2)) || usage
run="$1"
browser=yes
if (($# == 2)); then
  [[ "$2" == --no-browser ]] || usage
  browser=no
fi
[[ "$run" =~ ^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$ ]] || { say "not a run id: $run"; exit 64; }
[[ -n "${XDG_RUNTIME_DIR:-}" ]] || fail "XDG_RUNTIME_DIR is not set"
type -P socat >/dev/null || fail "socat not found"
if [[ "$browser" == yes ]]; then
  [[ -x "$BRAVE" ]] || fail "$BRAVE not found (--no-browser starts the API and the bridge)"
  [[ -n "${WAYLAND_DISPLAY:-}${DISPLAY:-}" ]] || fail "no display: run it in the desktop session"
fi
sock="$XDG_RUNTIME_DIR/hugin-api-$PORT.sock"
url="http://127.0.0.1:$PORT/"
[[ ! -e "$sock" ]] || fail "$sock exists already (scripts/explorer-api.sh running?)"
[[ -z "$(listening)" ]] || fail "something listens on port $PORT already"

tmp="$(mktemp -d "$XDG_RUNTIME_DIR/hugin-view.XXXXXX")"
profile=""
api=""
bridge=""
brave=""

# Stops process group PID with SIGNAL and waits up to TENTHS tenths of a second for PID.
stop_group() {
  local pid="$1" signal="$2" tenths="$3" i
  kill "-$signal" -- "-$pid" 2>/dev/null || return 0
  for ((i = 0; i < tenths; i++)); do
    kill -0 "$pid" 2>/dev/null || return 0
    sleep 0.1
  done
  return 1
}

cleanup() {
  local status=$?
  trap '' INT TERM HUP
  if [[ -n "$brave" && -n "$profile" ]]; then
    stop_group "$brave" TERM 100 || stop_group "$brave" KILL 20 || true
    # What Brave started outside its group (a crash handler) names the profile.
    pkill -TERM -f -- "$profile" 2>/dev/null || true
    for _ in $(seq 50); do
      pgrep -f -- "$profile" >/dev/null || break
      sleep 0.1
    done
    pkill -KILL -f -- "$profile" 2>/dev/null || true
  fi
  if [[ -n "$bridge" ]]; then
    stop_group "$bridge" TERM 50 || stop_group "$bridge" KILL 20 || true
  fi
  if [[ -n "$api" ]]; then
    # As a Ctrl-C in explorer-api.sh's terminal: hugin-jail stops its units and removes its
    # directories on the way out.
    stop_group "$api" INT 300 || stop_group "$api" TERM 100 || stop_group "$api" KILL 20 || true
  fi
  rm -rf "$tmp"
  local left=()
  [[ -z "$(listening)" ]] || left+=("a listener on port $PORT")
  [[ ! -e "$sock" ]] || left+=("$sock")
  [[ ! -e "$tmp" ]] || left+=("$tmp")
  if ((${#left[@]})); then
    say "left behind: ${left[*]}"
    status=1
  elif [[ -n "$api" ]]; then
    say "bridge closed, API stopped${profile:+, profile removed}; nothing listens on $PORT"
  fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP

say "starting the explorer API for run $run (in the jail, behind $sock)"
# Job control on for each background start: a process group of its own, which cleanup stops
# as a whole, and SIGINT not ignored (explorer-api.sh stops on it as on a Ctrl-C).
set -m
"$here/explorer-api.sh" "$run" --port "$PORT" >"$tmp/api.log" 2>&1 &
api=$!
set +m
health() { curl -s -o /dev/null -w '%{http_code}' --max-time 2 "$@" "${url}api/health" || true; }
up=no
for _ in $(seq 120); do
  [[ "$(health --unix-socket "$sock")" == 200 ]] && { up=yes; break; }
  kill -0 "$api" 2>/dev/null || break
  sleep 0.5
done
if [[ "$up" != yes ]]; then
  tail -n 20 "$tmp/api.log" >&2
  fail "the API did not answer on $sock"
fi

set -m
socat -d0 "TCP-LISTEN:$PORT,bind=127.0.0.1,reuseaddr,fork" "UNIX-CONNECT:$sock" \
  2>"$tmp/bridge.log" &
bridge=$!
set +m
for _ in $(seq 50); do
  [[ -n "$(listening)" ]] && break
  kill -0 "$bridge" 2>/dev/null || break
  sleep 0.1
done
[[ "$(health)" == 200 ]] || fail "the API does not answer through the bridge on 127.0.0.1:$PORT"
say "WARNING: the bridge 127.0.0.1:$PORT is open. Until this script ends, every local account"
say "and process on this machine can reach the API, which has no login (user decision D149)."
say "page: $url"

stop_hint="press Enter here or Ctrl-C"
if [[ "$browser" == yes ]]; then
  profile="$tmp/brave-profile"
  mkdir -m 0700 "$profile"
  set -m
  "$BRAVE" "--user-data-dir=$profile" "--disk-cache-dir=$profile/cache" "${BRAVE_FLAGS[@]}" \
    "$url" </dev/null >"$tmp/brave.log" 2>&1 &
  brave=$!
  set +m
  say "Brave with a fresh profile, removed afterwards"
  stop_hint="close Brave, $stop_hint"
fi
say "to stop: $stop_hint"

# Enter on a terminal stops; standard input at its end (a test, a pipe) does not.
stdin=open
status=0
while :; do
  if [[ -n "$brave" ]] && ! kill -0 "$brave" 2>/dev/null; then
    say "Brave closed"
    break
  fi
  kill -0 "$api" 2>/dev/null || { say "the API stopped"; status=1; break; }
  kill -0 "$bridge" 2>/dev/null || { say "the bridge stopped"; status=1; break; }
  if [[ "$stdin" == open ]]; then
    got=0
    read -r -t 1 _ || got=$?
    ((got == 0)) && break
    ((got > 128)) || stdin=closed
  else
    sleep 1
  fi
done
exit "$status"
