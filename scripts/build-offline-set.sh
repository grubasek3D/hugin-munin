#!/usr/bin/env bash
# Build the offline install set: every package in app/backend/poetry.lock (main and dev
# groups) as a wheel in vendor/wheels/, each checked against its hash in the lock. This is
# the one step that needs the network; scripts/offline-install.sh installs from the set
# with none.
#
#   scripts/build-offline-set.sh
#
# Needs Poetry with the export plugin (app/backend/pyproject.toml requires it; `poetry
# install` there adds it) and the dev venv app/backend/.venv. The set is for that venv's
# Python and this machine's platform: wheels are per Python version and CPU. Next to the
# wheels go requirements.txt (the lock exported, with hashes), a copy of poetry.lock and
# python-version, so the install can refuse a set that does not fit its checkout.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
backend="$repo/app/backend"
python="$backend/.venv/bin/python"
wheels="$repo/vendor/wheels"

fail() { echo "${0##*/}: $*" >&2; exit 1; }

[[ -x "$python" ]] || fail "$python not found: run poetry install in app/backend first"
poetry="$(type -P poetry)" || fail "poetry not found on PATH"

# Built aside and moved into place at the end: a failed build leaves the old set as it was.
staging="$repo/vendor/wheels.new"
rm -rf "$staging"
trap 'rm -rf "$staging"' EXIT
mkdir -p "$staging"

"$poetry" --directory="$backend" export --with=dev --format=requirements.txt \
  --output="$staging/requirements.txt"
# --only-binary: a package without a wheel fails here, not later as a build on the target.
"$python" -m pip download --isolated --disable-pip-version-check \
  --only-binary=:all: --require-hashes \
  --requirement="$staging/requirements.txt" --dest="$staging"
cp "$backend/poetry.lock" "$staging/poetry.lock"
"$python" -c 'import sys; print("%d.%d" % sys.version_info[:2])' >"$staging/python-version"

rm -rf "$wheels"
mv "$staging" "$wheels"
built=("$wheels"/*.whl)
echo "${0##*/}: ${#built[@]} wheels for Python $(<"$wheels/python-version") in $wheels"
