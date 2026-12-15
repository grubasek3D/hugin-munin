#!/usr/bin/env bash
# Fetch the explorer's dependencies (user decisions D85 and D92, 2026-11-13): the one
# networked step after scripts/install-node.sh, run by the user once. Two parts, both by
# default:
#
#   scripts/fetch-explorer-deps.sh              # both parts
#   scripts/fetch-explorer-deps.sh --python     # the API's Python packages
#   scripts/fetch-explorer-deps.sh --frontend   # the Angular skeleton and its npm cache
#
# --python: fastapi and uvicorn (plain uvicorn, without the [standard] extras) added to
# app/backend through Poetry, which writes pyproject.toml and poetry.lock and installs
# them into app/backend/.venv; then scripts/build-offline-set.sh rebuilds vendor/wheels/
# from the new lock.
#
# --frontend: app/frontend/ made by the Angular CLI's ng new, from the @angular/cli
# version pinned below (run through npx from vendor/npm-cache/, never installed
# globally), with every prompt answered by a flag; then npm install writes
# package-lock.json and fills vendor/npm-cache/, and npm ci --offline shows that the cache
# holds every package the lock names. It refuses to run when app/frontend/ exists, and a
# failed run removes the app/frontend/ it made. Every npm and ng command runs in the
# environment of scripts/fe (scripts/lib/frontend-env.sh), with the network allowed.
#
# Both parts are checked for what they need before either starts. At the end it prints
# what it added: the packages and their versions, and the size of vendor/npm-cache/.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
backend="$repo/app/backend"
# shellcheck source=lib/frontend-env.sh
source "$here/lib/frontend-env.sh"

# The API's packages, in the constraint style of pyproject.toml. FastAPI is held on its
# 0.141 line (user decision D96, 2026-11-13): from 0.142.0 on it requires
# opentelemetry-api, and .ai/rules/data-handling.md allows no telemetry package. 0.141.1
# (2026-07-29) is the last release without it. uvicorn: Poetry's caret, which for a 0.x
# version is its minor line; newest on PyPI on 2026-11-13: 0.54.0, no telemetry package.
PY_PACKAGES=("fastapi@~0.141.1" "uvicorn@^0.54.0")
# No package of these families may enter poetry.lock (.ai/rules/data-handling.md).
TELEMETRY_RE='^name = "(opentelemetry|sentry|posthog|datadog|ddtrace|langsmith)'
# The Angular CLI that makes the skeleton: the `latest` dist-tag on 2026-11-13 (D92,
# Angular 22). ng new writes the framework packages of the CLI's own line.
NG_CLI_VERSION=22.2.7
# The name ng new gives the workspace and the project (package.json, angular.json).
NG_PROJECT=hugin-explorer

fail() { echo "${0##*/}: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }
usage() { echo "usage: ${0##*/} [--python | --frontend]" >&2; exit 64; }

python_part=false
frontend_part=false
case "$#:${1:-}" in
  0:) python_part=true frontend_part=true ;;
  1:--python) python_part=true ;;
  1:--frontend) frontend_part=true ;;
  *) usage ;;
esac

if $python_part; then
  poetry="$(type -P poetry)" || fail "poetry not found on PATH"
  [[ -x "$backend/.venv/bin/python" ]] \
    || fail "$backend/.venv not found: run poetry install in app/backend first"
fi
if $frontend_part; then
  [[ ! -e "$FRONTEND_DIR" ]] || fail "$FRONTEND_DIR exists: refusing to overwrite it"
  frontend_env --online || exit 1
fi

# name version, one line per package in poetry.lock, sorted.
lock_packages() {
  awk '/^\[\[package\]\]$/ { getline; name = $3; getline; print name, $3 }' \
    "$backend/poetry.lock" | tr -d '"' | sort
}

if $python_part; then
  before="$(lock_packages)"
  step "poetry add ${PY_PACKAGES[*]}"
  "$poetry" --directory="$backend" --no-interaction add "${PY_PACKAGES[@]}"
  if grep -En "$TELEMETRY_RE" "$backend/poetry.lock"; then
    fail "poetry.lock now holds a telemetry package (above); remove it before going on:" \
      "git -C $repo checkout -- app/backend/pyproject.toml app/backend/poetry.lock," \
      "then poetry sync in app/backend"
  fi
  step "scripts/build-offline-set.sh"
  "$here/build-offline-set.sh"
  step "packages new or changed in poetry.lock"
  comm -13 <(printf '%s\n' "$before") <(lock_packages)
fi

if ! $frontend_part; then
  exit 0
fi

# A failed run leaves no half-made app/frontend/ behind; it did not exist at the start.
frontend_state=none
remove_half_made() {
  if [[ "$frontend_state" == started ]]; then
    rm -rf -- "$FRONTEND_DIR"
    echo "${0##*/}: failed; $FRONTEND_DIR removed" >&2
  fi
}
trap remove_half_made EXIT

ng_new=(
  ng new "$NG_PROJECT" --directory=frontend
  --interactive=false
  --skip-git
  --style=scss
  --ssr=false
  --routing=false
  --ai-config=none
  --package-manager=npm
  --test-runner=vitest
  --zoneless
  --strict
  --skip-install
)
# --interactive=false: nothing is asked; every answer is a flag here.
# --skip-git: no nested repository and no commit; this repository tracks app/frontend.
# --routing=false: one view (rules/frontend.md); the router comes when a view needs it.
# --ai-config=none: no configuration files for AI tools.
# --test-runner=vitest: ng test runs Vitest with jsdom, no browser (D92); --zoneless: no
#   zone.js (D92); --strict: TypeScript strict mode (rules/frontend.md).
# --skip-install: npm install runs next, with the repository's cache.
mkdir -p "$FRONTEND_NPM_CACHE"
frontend_state=started
step "npx --package=@angular/cli@$NG_CLI_VERSION -- ${ng_new[*]}"
(cd "$repo/app" && npx --yes --package="@angular/cli@$NG_CLI_VERSION" -- "${ng_new[@]}")
cd "$FRONTEND_DIR"
step "npm install"
npm install
step "npm ci --offline (the cache alone)"
npm ci --offline
frontend_state=done

step "Node $(node --version), npm $(npm --version); the frontend's direct packages"
npm ls --depth=0 || echo "(npm ls reports a problem: see above)"
count="$(node -e 'const l = require("./package-lock.json");
console.log(Object.keys(l.packages).filter((k) => k !== "").length)')"
step "$count packages in package-lock.json; npm cache: $(du -sh "$FRONTEND_NPM_CACHE" | cut -f1)"
