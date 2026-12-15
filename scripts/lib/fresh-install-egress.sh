# The egress stage of scripts/check-fresh-install.sh, sourced by it (and by its unit test).
#
# A fresh clone has no app/backend/.env, so it has no NEO4J_PASSWORD, and it has no graph
# store of its own: the store is a container with fixed names and port 54630, which the
# running hugin_poc stack holds. The jail's bridge for that port leads to that store, whose
# password lives in the main checkout's .env and may not be copied into the clone (D202).
# The tests below need that store, so the clone's check leaves them out and says so.
#
# What the phase-0 closing check proves (a fresh install starts and passes the egress test
# with no network) stays: every other egress test runs in the clone, the jail shows loopback
# alone, and the app's own egress guard is on. The excluded test is the ingest of the canary
# case into the real store (package 1.3a); the main checkout's run of `pytest -m egress`
# covers it with the store up.

# Node ids, as pytest prints them with --collect-only -qq (addopts has -v, so -q alone gives a tree).
STORE_EGRESS_TESTS=(
  "tests/test_canary.py::test_the_canary_case_through_ingest_on_the_model_is_clean"
)

# In the clone's app/backend, with its venv first on PATH. A test that was renamed or
# removed would silently stop being excluded, or the exclusion would hide nothing; and
# --deselect is a prefix match, so a later test whose id starts with a left-out id would be
# skipped with it. The id must therefore be collected, and be the only collected id that
# starts with it; otherwise the stage stops.
run_egress_stage() {
  local collected id args=() prefixed
  collected="$(pytest --collect-only -qq -m egress)" || return 1
  for id in "${STORE_EGRESS_TESTS[@]}"; do
    grep -Fxq -- "$id" <<<"$collected" \
      || { echo "egress stage: $id is not a collected egress test: update" \
        "scripts/lib/fresh-install-egress.sh" >&2; return 1; }
    prefixed="$(awk -v id="$id" 'index($0, id) == 1 { n++ } END { print n + 0 }' \
      <<<"$collected")"
    [[ "$prefixed" == 1 ]] \
      || { echo "egress stage: $prefixed collected ids start with $id: --deselect would" \
        "leave out more than one test" >&2; return 1; }
    args+=(--deselect "$id")
    echo "left out: $id"
  done
  echo "reason: it needs the graph store's login; a fresh clone has no NEO4J_PASSWORD and" \
    "no store of its own, and the running store's password is not copied into it"
  pytest -q -m egress "${args[@]}"
}
