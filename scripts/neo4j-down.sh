#!/usr/bin/env bash
# Stop the graph store (package 1.3a): the container hugin_poc_neo4j and nothing else. It
# stays, stopped, for its logs; the next scripts/neo4j-up.sh removes and recreates it. The
# data stays in var/neo4j/. A container of that name without the store's label is not ours
# and is left alone.
#
#   scripts/neo4j-down.sh
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"

# shellcheck source=lib/neo4j.sh
. "$here/lib/neo4j.sh"

fail() { echo "${0##*/}: $*" >&2; exit 1; }

if ! docker container inspect "$NEO4J_CONTAINER" >/dev/null 2>&1; then
  echo "${0##*/}: no container $NEO4J_CONTAINER"
  exit 0
fi
IFS='|' read -r running label < <(docker container inspect --format \
  "{{.State.Running}}|{{index .Config.Labels \"${NEO4J_LABEL%%=*}\"}}" "$NEO4J_CONTAINER")
[[ "$label" == "${NEO4J_LABEL#*=}" ]] \
  || fail "$NEO4J_CONTAINER has no label $NEO4J_LABEL: not ours, left alone"
if [[ "$running" == true ]]; then
  # The exact name: docker stop takes a name or an id, never a pattern.
  docker stop --timeout 60 "$NEO4J_CONTAINER" >/dev/null
  echo "${0##*/}: stopped $NEO4J_CONTAINER"
else
  echo "${0##*/}: $NEO4J_CONTAINER is not running"
fi
