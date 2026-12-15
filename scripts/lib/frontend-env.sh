# shellcheck shell=bash
# The environment of the explorer frontend's Node commands (user decisions D92 to D94,
# 2026-11-13; Playwright's browsers D116, 2026-11-14), shared by scripts/fe,
# scripts/fetch-explorer-deps.sh, scripts/fetch-playwright.sh and
# scripts/offline-install-frontend.sh. Sourced, not run; $repo must be set.

# Node 26 from scripts/install-node.sh, never the distribution's Node 18 on PATH.
FRONTEND_NODE=/opt/node
FRONTEND_NODE_MAJOR=26
FRONTEND_DIR="$repo/app/frontend"
# npm's cache for this repository alone, the frontend's offline set (gitignored): filled
# by scripts/fetch-explorer-deps.sh, read by npm ci --offline.
FRONTEND_NPM_CACHE="$repo/vendor/npm-cache"
# Playwright's browsers (D116): the headless shell that scripts/fetch-playwright.sh puts in
# the repository (gitignored), where the jail sees it read-only; $HOME is hidden there.
FRONTEND_BROWSERS="$repo/vendor/ms-playwright"

# Check Node, then set the environment for the commands that follow. npm runs offline,
# so a package missing from the cache fails instead of being fetched; --online is for
# scripts/fetch-explorer-deps.sh, the one networked step.
#
#   frontend_env || exit 1
frontend_env() {
  local node="$FRONTEND_NODE/bin/node" me="${0##*/}" version var
  if [[ ! -x "$node" ]]; then
    echo "$me: $node not found: install Node $FRONTEND_NODE_MAJOR" \
      "with scripts/install-node.sh" >&2
    return 1
  fi
  version="$("$node" --version)" || { echo "$me: $node does not run" >&2; return 1; }
  if [[ "$version" != "v$FRONTEND_NODE_MAJOR."* ]]; then
    echo "$me: $node is $version, not Node $FRONTEND_NODE_MAJOR:" \
      "run scripts/install-node.sh" >&2
    return 1
  fi
  # The caller's npm settings stay out (another registry, cache or offline setting), and so
  # do the caller's Playwright settings (another download host or browsers path).
  for var in $(compgen -e); do
    [[ "${var,,}" != npm_config_* && "$var" != PLAYWRIGHT_* ]] || unset "$var"
  done
  export PATH="$FRONTEND_NODE/bin:$PATH"
  export npm_config_cache="$FRONTEND_NPM_CACHE"
  if [[ "${1:-}" == --online ]]; then
    export npm_config_offline=false
  else
    export npm_config_offline=true
  fi
  # npm's own calls home off: the audit and fund requests and the update check.
  export npm_config_audit=false npm_config_fund=false npm_config_update_notifier=false
  # No package's install script runs, as in tools/supabase/.npmrc. The native parts of the
  # build (esbuild, rolldown, lmdb) come as prebuilt per-platform packages.
  export npm_config_ignore_scripts=true
  # The Angular CLI: no analytics prompt, and no offer to add completion to the shell's
  # rc file.
  export NG_CLI_ANALYTICS=false NG_FORCE_AUTOCOMPLETE=false
  # Playwright finds its browsers in the repository, and installing its packages never
  # downloads one (an offline npm ci included): only scripts/fetch-playwright.sh fetches a
  # browser, with Playwright's own installer.
  export PLAYWRIGHT_BROWSERS_PATH="$FRONTEND_BROWSERS" PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD=1
}
