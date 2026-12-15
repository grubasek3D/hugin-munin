#!/usr/bin/env bash
# Fetch the Python packages of the orchestration probe (decision 16, empirical step; user
# decisions D143 and D162, 2026-11-15): exact versions of every distribution the five
# candidates need, as wheels only, each checked against its SHA-256, into
# var/orchestration-probe/wheels/<candidate>/ (gitignored, under var/). Nothing is installed
# and nothing of a package runs: run.sh builds the venvs later, offline, from these files. A
# networked step under D114 as D143 extends it to Python packages, run on the host from the
# repository root, never in the jail:
#
#   scripts/fetch-orchestration-probe.sh --resolve-only   # resolve, list, fetch nothing
#   scripts/fetch-orchestration-probe.sh                  # fetch, check, write the list
#   scripts/fetch-orchestration-probe.sh --again          # the old set moved aside first
#
# In order; any failure stops the run and leaves var/ as it was:
#  1. Refuses inside the jail (JAIL_CHECKOUT set, lo the only network interface, or the
#     checkout read-only), without the app venv's base interpreter (the venvs' Python, read
#     from app/backend/.venv/pyvenv.cfg), and, without --again, when a set is there already.
#  2. A resolver: a throwaway venv in a temporary directory with the interpreter's own
#     bundled pip (ensurepip, offline). pip runs --isolated (no pip.conf, no PIP_ variable),
#     with no cache and the index named on every command line.
#  3. The shared constraints: psycopg, pydantic and their kin at the versions of
#     app/backend/poetry.lock (tools/fetchlist.py constraints).
#  4. The top-level pins (research/orchestration-probe/pins/*.txt) against the index: PyPI's
#     JSON per project; a pin the index lacks or has yanked is refused; the upload date and
#     the index's latest release are printed, with a note under 14 days (never a refusal).
#  5. Resolution per candidate: pip install --dry-run --only-binary=:all: --report, which
#     reads the index's metadata files and installs nothing; every file must be a wheel on
#     files.pythonhosted.org with the index's SHA-256 (tools/fetchlist.py plan).
#  6. PyPI's JSON of every resolved release (size, upload time, yanked, a second SHA-256).
#     --resolve-only prints the list here and stops.
#  7. Download: curl, HTTPS only, no redirect, no .curlrc, each distinct file once; then
#     tools/fetchlist.py assemble checks every SHA-256 against the index's twice, reads each
#     wheel as a zip (licence, compiled modules, .pth files, scripts, entry points, RECORD)
#     and writes the list.
#  8. Into place: var/orchestration-probe/wheels/<candidate>/ with a hash-pinned
#     requirements.txt each, var/orchestration-probe/lock.json and list.txt, and the same two
#     files as var/fetch/orchestration-probe-<UTC time>.{json,txt}: var/fetch is read-only in
#     the jail, so that copy is the one run.sh trusts. The list is printed at the end.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
probe="$repo/research/orchestration-probe"
fetchlist="$probe/tools/fetchlist.py"
dest="$repo/var/orchestration-probe"
INDEX=https://pypi.org/simple
JSON_API=https://pypi.org/pypi
FILES_HOST=https://files.pythonhosted.org/packages/
CANDIDATES=(plain burr llamaindex langgraph langchain)

me="${0##*/}"
fail() { echo "$me: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }
usage() { echo "usage: $me [--resolve-only | --again]" >&2; exit 64; }

resolve_only=false
again=false
case "$#:${1:-}" in
  0:) ;;
  1:--resolve-only) resolve_only=true ;;
  1:--again) again=true ;;
  *) usage ;;
esac

# The jail (deploy/devbox/hugin-jail) shows itself three ways, as in fetch-playwright.sh.
[[ -z "${JAIL_CHECKOUT:-}" ]] || fail "refusing to run in the jail (JAIL_CHECKOUT is set)"
others="$(awk -F: 'NR > 2 { gsub(/ /, "", $1); if ($1 != "lo") printf "%s ", $1 }' \
  /proc/self/net/dev)"
[[ -n "$others" ]] \
  || fail "refusing to run in a network jail: no network interface but lo; run it on the host"
[[ -w "$repo" ]] || fail "refusing to run: $repo is not writable (the read-only jail?)"

# The venvs' interpreter: the base of the app's venv, so the wheels fit what run.sh builds.
cfg="$repo/app/backend/.venv/pyvenv.cfg"
[[ -f "$cfg" ]] || fail "$cfg not found: the app's venv names the interpreter"
python="$(sed -n 's/^base-executable = //p' "$cfg")"
[[ -x "$python" ]] || fail "the app venv's interpreter $python is not there"
want="$(sed -n 's/^version = //p' "$cfg")"
have="$("$python" -I -c 'import platform; print(platform.python_version())')"
[[ "$have" == "$want" ]] || fail "$python is $have, the app's venv was made with $want"
type -P curl >/dev/null || fail "curl not found"

if ! $resolve_only && [[ -e "$dest/wheels" || -e "$dest/lock.json" ]] && ! $again; then
  fail "a set is there already ($dest); --again moves it aside and fetches anew"
fi

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
mkdir "$work/json" "$work/dl"
stamp="$(date -u +%Y%m%dT%H%M%SZ)"
# curl: no config file (-q first), HTTPS only, no redirect, fail on an HTTP error.
fetch() { curl -q --fail --silent --show-error --proto =https --max-redirs 0 -o "$2" "$1"; }

step "a resolver venv with $python's bundled pip (offline)"
"$python" -I -m venv "$work/resolver"
pip=("$work/resolver/bin/python" -I -m pip --isolated --disable-pip-version-check
  --no-cache-dir --no-input)
"${pip[@]}" --version | tee "$work/pip-version"
echo "$have ($python)" >"$work/python-version"

step "shared constraints from app/backend/poetry.lock"
"$python" -I "$fetchlist" constraints "$repo/app/backend/poetry.lock" \
  | tee "$work/constraints.txt"

step "the top-level pins against $JSON_API"
mapfile -t names < <(sed -e 's/#.*//' -e 's/==.*//' -e '/^ *$/d' "$probe"/pins/*.txt \
  | tr 'A-Z_.' 'a-z--' | sort -u)
for name in "${names[@]}"; do
  [[ "$name" =~ ^[a-z0-9-]+$ ]] || fail "unexpected package name in a pin: $name"
  fetch "$JSON_API/$name/json" "$work/json/$name.json"
done
"$python" -I "$fetchlist" pins "$probe/pins" "$work/json" | tee "$work/pins.txt" \
  || fail "a pin is not on the index or is yanked (above)"

step "resolution per candidate (pip install --dry-run, wheels only, nothing installed)"
: >"$work/files.tsv"
for c in "${CANDIDATES[@]}"; do
  echo "-- $c"
  "${pip[@]}" install --dry-run --quiet --ignore-installed --only-binary=:all: \
    --index-url "$INDEX" --report "$work/report-$c.json" \
    --requirement "$probe/pins/$c.txt" --constraint "$work/constraints.txt"
  "$python" -I "$fetchlist" plan "$work/report-$c.json" "$c" >>"$work/files.tsv"
  awk -F'\t' -v c="$c" '$6 == c { printf "   %s %s\n", $1, $2 }' "$work/files.tsv"
done

step "release metadata of every resolved file ($JSON_API)"
while IFS=$'\t' read -r name version; do
  [[ "$name" =~ ^[a-z0-9-]+$ && "$version" =~ ^[A-Za-z0-9.+!-]+$ ]] \
    || fail "unexpected name or version: $name $version"
  fetch "$JSON_API/$name/$version/json" "$work/json/$name-$version.json"
done < <(cut -f1,2 "$work/files.tsv" | sort -u)

if $resolve_only; then
  "$python" -I "$fetchlist" assemble "$work" "$repo" "$stamp" --resolve-only
  step "resolved, nothing downloaded (sizes from the index)"
  cat "$work/list.txt"
  exit 0
fi

step "download (each distinct wheel once)"
while IFS=$'\t' read -r filename url; do
  [[ "$url" == "$FILES_HOST"* && "$filename" == *.whl && "$filename" != */* ]] \
    || fail "refused: $url"
  echo "   $filename"
  fetch "$url" "$work/dl/$filename"
done < <(cut -f3,5 "$work/files.tsv" | sort -u)

step "hashes, wheel contents, the list"
"$python" -I "$fetchlist" assemble "$work" "$repo" "$stamp"

step "into place: $dest"
# shellcheck source=lib/private-var.sh
source "$here/lib/private-var.sh"
private_var "$repo" || exit 1
mkdir -p "$repo/var/fetch"
if $again && [[ -e "$dest" ]]; then
  old="$repo/var/orchestration-probe-old-$stamp"
  mv "$dest" "$old"
  echo "the previous set: ${old#"$repo"/}"
fi
mkdir -p -m 0700 "$dest"
staging="$dest/wheels.new"
mkdir "$staging"
for c in "${CANDIDATES[@]}"; do
  mkdir "$staging/$c"
  while IFS=$'\t' read -r filename; do
    cp "$work/dl/$filename" "$staging/$c/"
  done < <(awk -F'\t' -v c="$c" '$6 == c { print $3 }' "$work/files.tsv" | sort -u)
  cp "$work/requirements-$c.txt" "$staging/$c/requirements.txt"
done
mv "$staging" "$dest/wheels"
cp "$work/lock.json" "$dest/lock.json"
cp "$work/list.txt" "$dest/list.txt"
cp "$work/lock.json" "$repo/var/fetch/orchestration-probe-$stamp.json"
cp "$work/list.txt" "$repo/var/fetch/orchestration-probe-$stamp.txt"

step "what was fetched: var/fetch/orchestration-probe-$stamp.txt"
cat "$dest/list.txt"
