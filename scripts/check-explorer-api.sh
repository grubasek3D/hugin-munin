#!/usr/bin/env bash
# Check the explorer API's way in from the host's side (step EX-API): start it in the jail with
# scripts/explorer-api.sh, reach it through the bridge on the user's unix socket
# ($XDG_RUNTIME_DIR/hugin-api-PORT.sock, mode 0600; user decision D134), stop it as a Ctrl-C
# does, and check that nothing is left behind. The jail's own tests cannot do this: from
# inside, neither the user's runtime directory nor the user's service manager is in reach.
#
# It also checks the page (step EX-UI): / gives the built index.html with the content security
# policy, the page holds nothing the policy forbids (scripts/lib/explorer-page.py), and every
# file it names loads from this origin with the policy and the right type; then it makes the
# page's own calls for every fact (scripts/lib/explorer-calls.py). Build the page first
# (scripts/fe npm run build); without a build these checks fail.
#
#   scripts/check-explorer-api.sh RUN_ID [PORT]
#
# Every request goes through the socket with curl --unix-socket and names 127.0.0.1:PORT as
# host, as Brave behind scripts/explorer-view.sh's bridge does.
#
# Needs the database stack up (the API lists the store's ready indexes once at start). Calls no
# model. Prints ids, statuses and counts, never case text. Exit 0 when every check passed, 1
# otherwise.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
me="${0##*/}"
(($# == 1 || $# == 2)) || { echo "usage: $me RUN_ID [PORT]" >&2; exit 64; }
run="$1"
port="${2:-54680}"
[[ -n "${XDG_RUNTIME_DIR:-}" ]] || { echo "$me: XDG_RUNTIME_DIR is not set" >&2; exit 1; }
sock="$XDG_RUNTIME_DIR/hugin-api-$port.sock"
base="http://127.0.0.1:$port"
failed=0
check() {  # NAME EXPECTED GOT
  if [[ "$2" == "$3" ]]; then
    echo "ok    $1"
  else
    echo "FAIL  $1: expected $2, got $3"
    failed=1
  fi
}
# curl through the way in.
get() { curl --unix-socket "$sock" -s --max-time 5 "$@"; }
status() { get -o /dev/null -w '%{http_code}' "$@" || true; }
# The content security policy header of URL, as sent.
policy() {
  get -o /dev/null -D - "$1" \
    | sed -n 's/^[Cc]ontent-[Ss]ecurity-[Pp]olicy: *//p' | tr -d '\r' || true
}
# yes when POLICY allows only this origin's scripts and styles and nothing inline.
strict_policy() {
  local p="$1"
  [[ "$p" == *"default-src 'none'"* && "$p" == *"script-src 'self';"* \
    && "$p" == *"style-src 'self';"* && "$p" == *"connect-src 'self';"* \
    && "$p" != *unsafe* && "$p" != *http* && "$p" != *'*'* ]] && echo yes || echo no
}

if [[ -e "$sock" ]]; then
  echo "$me: $sock exists already (another --serve on $port?)" >&2
  exit 1
fi
log="$(mktemp)"
page="$(mktemp)"
trap 'rm -f "$log" "$page"' EXIT
# Job control on: the start script runs in a process group of its own, with SIGINT not
# ignored (a background job without job control ignores it), so a SIGINT to that group is what
# a terminal's Ctrl-C is.
set -m
"$here/explorer-api.sh" "$run" --port "$port" >"$log" 2>&1 &
leader=$!
set +m

up=no
for _ in $(seq 60); do
  sleep 1
  [[ "$(status "$base/api/health")" == 200 ]] && { up=yes; break; }
  kill -0 "$leader" 2>/dev/null || break
done
check "the API answers on $sock" yes "$up"
if [[ "$up" == yes ]]; then
  # The way in: this user's socket, closed to everyone else, and no TCP listener.
  check "the socket is this user's, mode 0600" "socket 600 $(id -un)" \
    "$(stat -c '%F %a %U' "$sock")"
  listen="$(systemctl --user show -p Listen --value "hugin-api-bridge-$port.socket")"
  check "the socket unit listens on the socket alone" "$sock (Stream)" "$listen"
  check "nothing listens on TCP port $port" "" "$(ss -ltnH "sport = :$port")"
  health="$(get "$base/api/health")"
  check "it serves run $run" yes "$([[ "$health" == *"\"run_id\":\"$run\""* ]] && echo yes || echo no)"
  check "a case" 200 "$(status "$base/api/cases")"
  case_id="$(sed -n 's/.*"case_id":"\([a-z0-9-]*\)".*/\1/p' <<<"$health")"
  check "the facts of $case_id" 200 "$(status "$base/api/cases/$case_id/facts")"
  check "the run of $case_id" 200 "$(status "$base/api/cases/$case_id/retrieval")"
  check "a write is refused" 405 "$(status -X POST "$base/api/cases")"
  check "a foreign host is refused" 400 "$(status -H "Host: rebound.example:$port" "$base/api/health")"
  check "localhost is served" 200 "$(status -H "Host: localhost:$port" "$base/api/health")"
  check "the docs page is off" 404 "$(status "$base/docs")"
  # The page (EX-UI): the built bundle on the same origin, under the content security policy.
  check "/ gives the page" 200 \
    "$(get -o "$page" -w '%{http_code}' "$base/" || true)"
  csp="$(policy "$base/")"
  check "the page carries the policy" yes "$(strict_policy "$csp")"
  check "the policy requires Trusted Types (D155)" yes \
    "$([[ "$csp" == *"require-trusted-types-for 'script'"* ]] && echo yes || echo no)"
  problems="$(python3 -I "$here/lib/explorer-page.py" "$page" | sed -n 's/^problem //p' || true)"
  check "the page holds nothing the policy forbids" "" "$problems"
  assets="$(python3 -I "$here/lib/explorer-page.py" "$page" | sed -n 's/^asset //p' || true)"
  check "the page loads its script" yes "$(grep -q '\.js$' <<<"$assets" && echo yes || echo no)"
  for asset in $assets; do
    check "$asset loads" 200 "$(status "$base/$asset")"
    check "$asset carries the policy" "$csp" "$(policy "$base/$asset")"
    type="$(get -o /dev/null -w '%{content_type}' "$base/$asset" || true)"
    case "$asset" in
      *.js) check "$asset is a script" text/javascript "${type%%;*}" ;;
      *.css) check "$asset is a stylesheet" text/css "${type%%;*}" ;;
    esac
  done
  config="$(get "$base/config.json" | tr -d ' \n')"
  check "config.json names the API on this origin" '{"apiBase":"/api"}' "$config"
  # The page's own calls for every fact, on the served run (counts and ids only).
  calls="$(python3 -I "$here/lib/explorer-calls.py" "$base" "$case_id" "$sock" 2>&1 || true)"
  echo "      ${calls%%$'\n'*}"
  check "the page's calls mark every quote and rank every gold fact" "" \
    "$(grep -v '^facts ' <<<"$calls" || true)"
  # What a jailed process could do to its socket directory: swap the socket for a symbolic link
  # to the session bus. The proxy resolves it behind the jail's walls, where /run is empty, so
  # the bus does not answer its handshake (a socat on the host would reach it).
  api_dir="$(find "$XDG_RUNTIME_DIR" -maxdepth 1 -name 'hugin-api.*' | head -n 1)"
  if [[ -S "$XDG_RUNTIME_DIR/bus" && -S "$api_dir/api.sock" ]]; then
    ln -sfn "$XDG_RUNTIME_DIR/bus" "$api_dir/api.sock"
    uid_hex="$(printf '%s' "$(id -u)" | od -An -tx1 | tr -d ' \n')"
    reply="$(printf '\0AUTH EXTERNAL %s\r\n' "$uid_hex" \
      | timeout 5 socat -t 2 - "UNIX-CONNECT:$sock" 2>/dev/null | head -c 2 || true)"
    check "a socket swapped for a link to the session bus reaches nothing" "" "$reply"
  else
    echo "skip  the link test (no session bus socket or no API socket directory)"
  fi
fi

kill -INT -- "-$leader" 2>/dev/null || true
for _ in $(seq 20); do
  kill -0 "$leader" 2>/dev/null || break
  sleep 1
done
sleep 1
check "the start script ended" no "$(kill -0 "$leader" 2>/dev/null && echo yes || echo no)"
units="$(systemctl --user list-units --all --no-legend 'hugin-jail-*' "hugin-api-bridge-$port.*" \
  | wc -l)"
check "no unit left" 0 "$units"
check "the socket is gone" no "$([[ -e "$sock" ]] && echo yes || echo no)"
left="$(find "$XDG_RUNTIME_DIR" -maxdepth 1 -name 'hugin-api.*' | wc -l)"
check "no socket directory left" 0 "$left"
if ((failed)); then
  echo "--- the API's output (ids and statuses only)"
  cat "$log"
fi
exit "$failed"
