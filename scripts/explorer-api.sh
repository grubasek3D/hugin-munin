#!/usr/bin/env bash
# The case explorer's API (step EX-API) in the app's network jail, reachable by this user only,
# through a unix socket in the user's runtime directory (user decision D134, 2026-11-15).
#
#   scripts/explorer-api.sh RUN_ID              # on $XDG_RUNTIME_DIR/hugin-api-54680.sock
#   scripts/explorer-api.sh RUN_ID --port 54681 # on $XDG_RUNTIME_DIR/hugin-api-54681.sock
#
# RUN_ID is a run of the retrieval sheet under var/retrieval/ (python -m hugin retrieval-sheet
# writes one); it names the case. The API starts only if that run is fresh (its agreement
# check passed, the same embedder spec, index ids, key and procedures as now; .ai/rules/
# backend.md) and refuses with every reason otherwise. It needs the database stack up: the
# freshness check lists the store's ready indexes once. No model or embedder is called.
#
# Runs python -m hugin api in the jail through deploy/devbox/hugin-jail --serve: the API listens
# on a unix socket in the jail, and a socket-activated proxy with no network bridges the host's
# $XDG_RUNTIME_DIR/hugin-api-PORT.sock (mode 0600) to it (deploy/devbox/README.md). PORT
# names the socket and the host name the API takes (127.0.0.1:PORT). Ctrl-C stops the API and
# the bridge. On this host: curl --unix-socket SOCKET http://127.0.0.1:PORT/api/health; the
# page in Brave: scripts/explorer-view.sh RUN_ID (user decision D149), the one way to look at
# it. The SSH tunnel from another machine (D86) left the rules on 2026-12-12 (user decision
# 11): this host has no SSH server, so it never worked.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
me="${0##*/}"
usage() { echo "usage: $me RUN_ID [--port PORT]" >&2; exit 64; }

(($# == 1 || $# == 3)) || usage
run="$1"
port=54680
if (($# == 3)); then
  [[ "$2" == --port ]] || usage
  port="$3"
fi
[[ "$run" =~ ^[0-9]{8}T[0-9]{6}Z-[0-9a-f]{6}$ ]] || { echo "$me: not a run id: $run" >&2; exit 64; }

[[ -n "${XDG_RUNTIME_DIR:-}" ]] || { echo "$me: XDG_RUNTIME_DIR is not set" >&2; exit 1; }
# The socket hugin-jail --serve makes for this port.
way_in="$XDG_RUNTIME_DIR/hugin-api-$port.sock"
echo "$me: API on $way_in, this user only" >&2
echo "$me: here: curl --unix-socket $way_in http://127.0.0.1:$port/api/health" >&2
echo "$me: to see the page in Brave, scripts/explorer-view.sh $run instead" >&2
exec "$repo/deploy/devbox/hugin-jail" --serve "$port" \
  python -m hugin api --run "$run" --uds /run/hugin/api/api.sock
