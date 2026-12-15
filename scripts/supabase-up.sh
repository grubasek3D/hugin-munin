#!/usr/bin/env bash
# Start this repository's Supabase stack, hugin_poc (package 0.7), only behind its network
# cut. Before the start: the firewall unit hugin-poc-firewall must be active
# (deploy/devbox/), and the stack's network is created with the bridge name the unit's rules
# match, br-hugin-poc (scripts/lib/hugin-poc-network.sh, shared with scripts/neo4j-up.sh).
# After the start, every hugin_poc container must be on that network and on no other, with
# the DNS server from tools/supabase/docker-shim/ and its ports on 127.0.0.1 only; otherwise
# the stack is stopped again. Then every container gets restart=no: the stack never comes
# back by itself when Docker starts at boot, before the firewall unit and without these
# checks (user decision 2026-10-22).
#
#   scripts/supabase-up.sh                  # the whole stack
#   scripts/supabase-up.sh -x edge-runtime  # arguments go to `supabase start`
#
# The CLI is the pinned one, through tools/supabase/supabase, and it starts the stack from
# its network jail, deploy/devbox/supabase-jail: no network, Docker's socket and bridges to
# the stack's API and database ports only. Exit status: the CLI's, or 1 when a check fails.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
cli="$repo/tools/supabase/supabase"
jail="$repo/deploy/devbox/supabase-jail"

# shellcheck source=lib/hugin-poc-network.sh
. "$here/lib/hugin-poc-network.sh"

PROJECT=hugin_poc
NETWORK="$HUGIN_POC_NETWORK"
UNIT="$HUGIN_POC_UNIT"
DNS="$HUGIN_POC_DNS"

fail() { echo "${0##*/}: $*" >&2; exit 1; }

systemctl is-active --quiet "$UNIT" \
  || fail "$UNIT is not active: the stack starts only behind its network cut" \
    "(deploy/devbox/install-hugin-poc-firewall.sh)"

hugin_poc_network || exit 1

status=0
"$jail" "$cli" start --network-id "$NETWORK" "$@" || status=$?

# Every container of the project, by label and by name, so that one the CLI labelled
# differently is not missed.
mapfile -t containers < <(
  {
    docker ps -aq --filter "label=com.supabase.cli.project=$PROJECT"
    docker ps -aq --filter "name=_${PROJECT}\$"
  } | sort -u
)
stray=()
for id in "${containers[@]}"; do
  IFS='|' read -r name mode networks dns ports < <(docker inspect --format \
    '{{.Name}}|{{.HostConfig.NetworkMode}}|{{range $k, $v := .NetworkSettings.Networks}}{{$k}},{{end}}|{{range .HostConfig.Dns}}{{.}},{{end}}|{{range $p, $b := .NetworkSettings.Ports}}{{range $b}}{{.HostIp}},{{end}}{{end}}' \
    "$id")
  why=()
  [[ "$mode" == "$NETWORK" && "$networks" == "$NETWORK," ]] \
    || why+=("network mode $mode, networks ${networks%,}")
  [[ "$dns" == "$DNS," ]] || why+=("DNS '${dns%,}', not $DNS")
  [[ -z "$(tr -d , <<<"${ports//127.0.0.1/}")" ]] || why+=("ports on ${ports%,}")
  ((${#why[@]} == 0)) || stray+=("${name#/}: $(IFS=';'; echo "${why[*]}")")
done
if ((${#stray[@]})); then
  echo "${0##*/}: containers not as the cut needs them, stopping the stack:" >&2
  printf '  %s\n' "${stray[@]}" >&2
  "$cli" stop || true
  exit 1
fi
if ((${#containers[@]})); then
  docker update --restart=no "${containers[@]}" >/dev/null
fi
if ((status == 0)); then
  ((${#containers[@]})) || fail "the CLI reported a start, but no $PROJECT container exists"
  echo "${0##*/}: ${#containers[@]} containers, all on $NETWORK only, DNS $DNS, ports on" \
    "127.0.0.1, no restart at boot"
fi
exit "$status"
