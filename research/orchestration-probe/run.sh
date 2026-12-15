#!/usr/bin/env bash
# Run the orchestration probe (decision 16, empirical step; user decision D162): build each
# candidate's venv offline from the fetched wheels, set up the probe's own schemas and roles,
# run every probe in the app's network jail, then on the host for the candidates whose jail
# run shows no attempt the guard did not see, and write the evidence. From the repository
# root, on the host, after scripts/fetch-orchestration-probe.sh:
#
#   research/orchestration-probe/run.sh                  # all five, jail then host
#   research/orchestration-probe/run.sh --only burr      # one (or a,b,c)
#   research/orchestration-probe/run.sh --mode jail      # jail only, no host run
#   research/orchestration-probe/run.sh --scripted       # no model: plumbing only
#   research/orchestration-probe/run.sh --drop           # remove the probe's schemas, roles
#
# In order; any failure stops the run:
#  1. Refuses in the jail; needs the fetched set: the newest
#     var/fetch/orchestration-probe-*.json (read-only in the jail, so trusted) must equal
#     var/orchestration-probe/lock.json, and every wheel must match its SHA-256 there.
#  2. Venvs in research/orchestration-probe/.venvs/<candidate> (gitignored; read-only in
#     the jail, unlike var/), made afresh from the app venv's base interpreter with no pip,
#     filled by the app venv's pip (--python) with --no-index, --require-hashes, --no-deps,
#     wheels only, in an empty network namespace when unshare can make one; pip check; the
#     inventory (tools/inventory.py, run with -S so no .pth file runs).
#  3. LangGraph's DDL: our migrations/langgraph.sql and langchain.sql against the installed
#     checkpointer's MIGRATIONS (tools/lgddl.py reads the file, runs nothing).
#  4. Database: the owner's URL from the Supabase CLI for one command
#     (scripts/lib/db-admin-url.sh), tools/dbadmin.py setup: schemas orch_probe_<candidate>,
#     roles hugin_probe_<candidate> and hugin_probe_forger, the migrations; never public,
#     never hugin_app. On exit, whatever happened: dbadmin.py finish (statements per role,
#     roles to NOLOGIN, the password file removed).
#  5. The jail: deploy/devbox/hugin-jail runs tools/orchestrate.py --mode jail (guard
#     recording, strace on every process).
#  6. The gate per candidate (tools/report.py --gate), then tools/orchestrate.py --mode host
#     for the open ones (guard enforcing, strace on every process).
#  7. The report: var/orchestration-probe/runs/<UTC time>/summary.md and, per candidate,
#     evidence.json and report.md.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
tools="$here/tools"
venvs="$here/.venvs"
dest="$repo/var/orchestration-probe"
app_python="$repo/app/backend/.venv/bin/python"
ALL=(plain burr llamaindex langgraph langchain)
# shellcheck source=../../scripts/lib/db-admin-url.sh
source "$repo/scripts/lib/db-admin-url.sh"

me="${0##*/}"
fail() { echo "$me: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }
usage() {
  echo "usage: $me [--only A[,B]] [--mode jail|both] [--scripted]" \
    "[--probes P[,Q]] | --drop" >&2
  exit 64
}

only=""
mode=both
model=router
probes=""
drop=false
while (($#)); do
  case "$1" in
    --only) only="${2:?}"; shift 2 ;;
    --mode) mode="${2:?}"; shift 2 ;;
    --scripted) model=scripted; shift ;;
    --probes) probes="${2:?}"; shift 2 ;;
    --drop) drop=true; shift ;;
    *) usage ;;
  esac
done
# No host run without the jail run before it: the gate needs its evidence.
[[ "$mode" =~ ^(jail|both)$ ]] || usage
candidates=("${ALL[@]}")
if [[ -n "$only" ]]; then
  IFS=, read -r -a candidates <<<"$only"
  for c in "${candidates[@]}"; do
    [[ " ${ALL[*]} " == *" $c "* ]] || fail "unknown candidate: $c"
  done
fi

[[ -z "${JAIL_CHECKOUT:-}" ]] || fail "refusing to run in the jail (JAIL_CHECKOUT is set)"
others="$(awk -F: 'NR > 2 { gsub(/ /, "", $1); if ($1 != "lo") printf "%s ", $1 }' \
  /proc/self/net/dev)"
[[ -n "$others" ]] || fail "refusing to run in a network jail: run it on the host"
[[ -x "$app_python" ]] || fail "$app_python not found"
cfg="$repo/app/backend/.venv/pyvenv.cfg"
python="$(sed -n 's/^base-executable = //p' "$cfg")"
[[ -x "$python" ]] || fail "the app venv's interpreter $python is not there"
type -P strace >/dev/null || fail "strace not found"

admin() {
  local url
  url="$(db_admin_url "$repo")" || return 1
  HUGIN_ADMIN_DATABASE_URL="$url" "$app_python" -I "$tools/dbadmin.py" "$@"
}

if $drop; then
  admin drop "$dest/runs/drop"
  rm -rf "$dest/runs/drop"
  exit 0
fi

step "the fetched set"
mapfile -t locks < <(find "$repo/var/fetch" -maxdepth 1 -name 'orchestration-probe-*.json' \
  | sort)
((${#locks[@]})) || fail "no var/fetch/orchestration-probe-*.json: fetch first"
trusted="${locks[-1]}"
cmp -s "$trusted" "$dest/lock.json" \
  || fail "$dest/lock.json differs from ${trusted#"$repo"/}: refetch"
echo "list: ${trusted#"$repo"/}"

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
run="$dest/runs/$stamp"
mkdir -p -m 0700 "$run/venv" "$run/db"
echo "run: ${run#"$repo"/}"

netns=false
if unshare --map-current-user --net true 2>/dev/null; then
  netns=true
fi
offline() {
  if $netns; then
    unshare --map-current-user --net -- "$@"
  else
    "$@"
  fi
}

step "venvs, offline$($netns || echo ' (no network namespace: --no-index only)')"
for c in "${candidates[@]}"; do
  echo "-- $c"
  wheels="$dest/wheels/$c"
  "$python" -I "$tools/fetchlist.py" verify "$trusted" "$c" "$wheels" "$run/venv/$c.req"
  rm -rf "${venvs:?}/$c"
  mkdir -p "$venvs"
  offline "$python" -I -m venv --without-pip "$venvs/$c"
  offline "$app_python" -I -m pip --python "$venvs/$c/bin/python" install --isolated \
    --disable-pip-version-check --no-cache-dir --no-input --no-index --find-links "$wheels" \
    --only-binary=:all: --require-hashes --no-deps --quiet --requirement "$run/venv/$c.req"
  offline "$app_python" -I -m pip --python "$venvs/$c/bin/python" check --isolated \
    --disable-pip-version-check
  offline "$venvs/$c/bin/python" -I -S "$tools/inventory.py" \
    --lock "$repo/app/backend/poetry.lock" >"$run/venv/$c.json"
done
echo "{\"network_namespace\": $netns}" >"$run/venv/offline.json"

step "LangGraph's DDL against our migrations"
echo '{"identical": null}' >"$run/db/lgddl.json"
for c in langgraph langchain; do
  [[ " ${candidates[*]} " == *" $c "* ]] || continue
  "$python" -I "$tools/lgddl.py" "$venvs/$c" "$here/migrations/$c.sql" \
    | tee "$run/db/lgddl.json" \
    || fail "migrations/$c.sql differs from the installed MIGRATIONS (above)"
done

step "database: schemas, roles, migrations"
admin setup "$run"
finish() {
  local status=$?
  admin finish "$run" || echo "$me: dbadmin.py finish failed; run --drop" >&2
  exit "$status"
}
trap finish EXIT

list="$(IFS=,; echo "${candidates[*]}")"
args=(--run-dir "$run" --candidates "$list" --model "$model")
[[ -z "$probes" ]] || args+=(--probes "$probes")

step "the jail"
"$repo/deploy/devbox/hugin-jail" "$python" -I "$tools/orchestrate.py" --mode jail "${args[@]}"

if [[ "$mode" == both ]]; then
  open=()
  for c in "${candidates[@]}"; do
    if "$python" -I "$tools/report.py" "$run" --gate "$c"; then
      open+=("$c")
    fi
  done
  if ((${#open[@]})); then
    step "the host: ${open[*]}"
    host_args=(--run-dir "$run" --candidates "$(IFS=,; echo "${open[*]}")" --model "$model")
    [[ -z "$probes" ]] || host_args+=(--probes "$probes")
    "$python" -I "$tools/orchestrate.py" --mode host "${host_args[@]}"
  else
    echo "no candidate passed the gate: no host run"
  fi
fi

step "the report"
admin finish "$run"
trap - EXIT
"$python" -I "$tools/report.py" "$run"
cat "$run/summary.md"
