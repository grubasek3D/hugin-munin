#!/usr/bin/env bash
# Install the explorer's frontend from the offline set, with no network: a fresh
# app/frontend/node_modules from the npm cache, every package checked against its
# integrity hash in package-lock.json. npm runs with --offline, so a package missing from
# the cache fails the install instead of being fetched; the half-made node_modules is
# removed. The frontend's counterpart of scripts/offline-install.sh.
#
#   scripts/offline-install-frontend.sh             # the cache in vendor/npm-cache/
#   scripts/offline-install-frontend.sh CACHE_DIR   # a cache carried in from elsewhere
#
# The cache comes from scripts/fetch-explorer-deps.sh. Node 26 must be in /opt/node
# (scripts/install-node.sh), and the environment is that of scripts/fe
# (scripts/lib/frontend-env.sh). An existing node_modules is refused: remove it first.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
# shellcheck source=lib/frontend-env.sh
source "$here/lib/frontend-env.sh"

fail() { echo "${0##*/}: $*" >&2; exit 1; }

(($# <= 1)) || { echo "usage: ${0##*/} [CACHE_DIR]" >&2; exit 64; }
cache="$(cd "${1:-$FRONTEND_NPM_CACHE}" 2>/dev/null && pwd)" \
  || fail "no npm cache in ${1:-$FRONTEND_NPM_CACHE}: fill it with scripts/fetch-explorer-deps.sh"
[[ -d "$cache/_cacache" ]] \
  || fail "no npm cache in $cache: fill it with scripts/fetch-explorer-deps.sh"
[[ -f "$FRONTEND_DIR/package-lock.json" ]] || fail "$FRONTEND_DIR/package-lock.json not found"
[[ ! -e "$FRONTEND_DIR/node_modules" ]] \
  || fail "$FRONTEND_DIR/node_modules exists: remove it for a fresh install"
frontend_env || exit 1
export npm_config_cache="$cache"

cd "$FRONTEND_DIR"
if ! npm ci --offline; then
  rm -rf node_modules
  fail "install failed, $FRONTEND_DIR/node_modules removed"
fi
echo "${0##*/}: installed into $FRONTEND_DIR/node_modules from $cache"
