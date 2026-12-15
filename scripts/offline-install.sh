#!/usr/bin/env bash
# Install the backend from the offline set, with no network: a fresh venv in
# app/backend/.venv, every package from the set's wheels, each checked against its hash in
# the lock. pip gets no index, so a package missing from the set fails the install instead
# of being fetched; the half-made venv is removed.
#
#   scripts/offline-install.sh               # the set in vendor/wheels/ of this checkout
#   scripts/offline-install.sh WHEEL_DIR     # a set carried in from elsewhere
#
# The set comes from scripts/build-offline-set.sh. One built from another poetry.lock, or
# for another Python version, is refused before anything is installed, and so is an
# existing venv: remove it first. python3 on PATH makes the venv.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
backend="$repo/app/backend"
venv="$backend/.venv"
wheels="${1:-$repo/vendor/wheels}"

fail() { echo "${0##*/}: $*" >&2; exit 1; }

[[ -f "$wheels/requirements.txt" ]] \
  || fail "no offline set in $wheels: build it with scripts/build-offline-set.sh"
cmp -s "$wheels/poetry.lock" "$backend/poetry.lock" \
  || fail "the set in $wheels was built from another poetry.lock: rebuild it"
python="$(type -P python3)" || fail "python3 not found on PATH"
want="$(<"$wheels/python-version")"
have="$("$python" -c 'import sys; print("%d.%d" % sys.version_info[:2])')"
[[ "$have" == "$want" ]] || fail "the set is for Python $want, but $python is $have"
[[ ! -e "$venv" ]] || fail "$venv exists: remove it for a fresh install"

"$python" -m venv "$venv"
if ! "$venv/bin/python" -m pip install --isolated --no-index --disable-pip-version-check \
  --find-links="$wheels" --only-binary=:all: --require-hashes \
  --requirement="$wheels/requirements.txt"; then
  rm -rf "$venv"
  fail "install failed, $venv removed"
fi
echo "${0##*/}: installed into $venv from $wheels"
