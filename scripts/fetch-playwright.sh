#!/usr/bin/env bash
# Fetch Playwright for the explorer's browser end-to-end tests (user decisions D112, D114 and
# D116, 2026-11-14): @playwright/test at the exact version pinned below, added to app/frontend
# as a dev dependency, and Chromium's headless shell, the only browser, into
# vendor/ms-playwright/ (gitignored; the jail sees it read-only). A networked step under D114,
# run on the host from the repository root, never in the jail:
#
#   scripts/fetch-playwright.sh              # fetch, check, write the list
#   scripts/fetch-playwright.sh --metadata   # the registry's data only, nothing fetched
#
# In order; any failure stops the run:
#  1. Refuses inside the jail (JAIL_CHECKOUT set, lo the only network interface, or the
#     checkout read-only), without Node 26 in /opt/node, without app/frontend and its lock,
#     with an app/frontend/.npmrc, and when Playwright is there already (in package.json or
#     vendor/ms-playwright/).
#  2. npm view: the registry's metadata of the pinned version. Refused when it is missing,
#     deprecated or its engines do not accept this Node; its age and the registry's latest
#     release are printed. --metadata stops here.
#  3. npm install --package-lock-only: package.json and package-lock.json get the exact
#     version, with integrity hashes; no package is downloaded yet. The new lock is checked
#     (scripts/lib/npm-lock-check.cjs lock): a name that looks like telemetry, an entry without
#     a sha512 integrity hash or resolved from another registry, an entry of the old lock
#     changed or removed, engines that do not accept this Node. On a refusal both files are put
#     back as they were, and the refused lock is kept for review.
#  4. npm ci: the packages into app/frontend/node_modules and their tarballs into
#     vendor/npm-cache/ for later offline installs, checked against the lock and engines.
#  5. Playwright's own installer: first with --dry-run, which lists the browsers with their
#     versions, install locations and download URLs (refused unless it lists the headless
#     shell and nothing but ffmpeg beside it), then for real: playwright install --only-shell
#     chromium, into PLAYWRIGHT_BROWSERS_PATH=vendor/ms-playwright, without --with-deps (no
#     apt). Afterwards vendor/ms-playwright/ must hold the dry run's directories and nothing
#     else but Playwright's bookkeeping.
#  6. Offline checks, in an empty network namespace when unshare can make one: npm ci
#     --offline from the cache alone, npx playwright --version, and the headless shell's
#     executable under vendor/ms-playwright/ (found, not run).
#  7. The list of what was fetched, var/fetch/playwright-<UTC time>.txt, written as the run
#     goes and printed at the end: the registry's metadata, the new npm packages (names,
#     versions, integrity hashes, URLs), the dry run's browsers (versions, revisions, URLs),
#     the installer's download lines and host-check warning, and each browser tree's file
#     count and size with a SHA-256 over every file. Playwright deletes each archive once it is
#     unpacked, so the trees' hashes stand in for the archives': one line per file in
#     var/fetch/playwright-<UTC time>.sha256, checkable with sha256sum -c from
#     vendor/ms-playwright/. Kept beside it: package.json and the lock as they were before the
#     run (.before/) and the installer's output (.install.log).
#
# Every npm and npx command runs in scripts/fe's environment (scripts/lib/frontend-env.sh)
# with the network allowed, the registry named on the command line, no install scripts, no
# user .npmrc and no PLAYWRIGHT_ variable of the caller's. A failure after step 3 prints how to
# undo the run.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
# shellcheck source=lib/frontend-env.sh
source "$here/lib/frontend-env.sh"
checker="$here/lib/npm-lock-check.cjs"

# The package, exact (D114). Chosen offline on 2026-11-14, with no registry access (step PW0),
# from what was known of Playwright's releases: engines.node >=18, so Node 26 is accepted; the
# headless shell installed alone with --only-shell (from 1.49); three packages
# (@playwright/test, playwright, playwright-core) and fsevents, optional and macOS only.
# Newer releases are preferred (D98): --metadata shows the registry's latest one before
# anything is fetched, and this line is the only one to change.
PW_PACKAGE=@playwright/test
PW_VERSION=1.65.1
REGISTRY=https://registry.npmjs.org/
# What the dry run may list: the headless shell, and ffmpeg, which Playwright installs with
# every Chromium (for video). A full Chromium ("chromium") or any other browser is refused.
SHELL_NAME=chromium-headless-shell
BROWSERS_ALLOWED=("$SHELL_NAME" ffmpeg)
# The headless shell's executable: headless_shell in Playwright's own Chromium builds,
# chrome-headless-shell in the Chrome for Testing builds that Playwright uses from 1.57.
SHELL_EXES=(headless_shell chrome-headless-shell)

me="${0##*/}"
fail() { echo "$me: $*" >&2; exit 1; }
step() { printf '\n== %s\n' "$*"; }
usage() { echo "usage: $me [--metadata]" >&2; exit 64; }
rel() { echo "${1#"$repo"/}"; }
# A file's lines with the checkout's path left out, for the list.
rel_lines() {
  local line
  while IFS= read -r line || [[ -n "$line" ]]; do
    printf '%s\n' "${line//"$repo"\//}"
  done <"$1"
}

metadata_only=false
case "$#:${1:-}" in
  0:) ;;
  1:--metadata) metadata_only=true ;;
  *) usage ;;
esac

# The jail (deploy/devbox/hugin-jail) shows itself three ways: its part inside sets
# JAIL_CHECKOUT, its network namespace has no interface but lo, and the checkout is read-only.
[[ -z "${JAIL_CHECKOUT:-}" ]] || fail "refusing to run in the jail (JAIL_CHECKOUT is set)"
others="$(awk -F: 'NR > 2 { gsub(/ /, "", $1); if ($1 != "lo") printf "%s ", $1 }' \
  /proc/self/net/dev)"
[[ -n "$others" ]] \
  || fail "refusing to run in a network jail: no network interface but lo; run it on the host"
[[ -w "$repo" ]] || fail "refusing to run: $repo is not writable (the read-only jail?)"

frontend_env --online || exit 1
# No user configuration either: no other registry, scoped registry or token from ~/.npmrc.
export npm_config_userconfig=/dev/null
[[ -f "$FRONTEND_DIR/package.json" && -f "$FRONTEND_DIR/package-lock.json" ]] \
  || fail "$FRONTEND_DIR/package.json or package-lock.json not found"
[[ ! -e "$FRONTEND_DIR/.npmrc" ]] \
  || fail "$FRONTEND_DIR/.npmrc exists: it could name another registry; remove it first"
if ! $metadata_only; then
  [[ ! -e "$FRONTEND_BROWSERS" ]] \
    || fail "$FRONTEND_BROWSERS exists: remove it for a fresh fetch"
  if grep -qF "\"$PW_PACKAGE\"" "$FRONTEND_DIR/package.json"; then
    fail "$PW_PACKAGE is in $FRONTEND_DIR/package.json already: put package.json and" \
      "package-lock.json back first"
  fi
fi

work="$(mktemp -d)"
state=start
on_exit() {
  local status=$?
  rm -rf "$work"
  ((status)) || return 0
  case "$state" in
    lock)
      cp -p "$before/package.json" "$before/package-lock.json" "$FRONTEND_DIR/"
      echo "$me: package.json and package-lock.json put back as they were;" \
        "nothing was installed" >&2
      ;;
    install)
      cat >&2 <<EOF
$me: failed after npm changed app/frontend. To undo, from the repository root:
  b=$(rel "$before")
  cp "\$b"/package*.json app/frontend/
  rm -rf app/frontend/node_modules vendor/ms-playwright
  scripts/offline-install-frontend.sh
What was fetched so far: $(rel "$list")
EOF
      ;;
  esac
}
trap on_exit EXIT
cd "$FRONTEND_DIR"

step "npm view $PW_PACKAGE@$PW_VERSION ($REGISTRY)"
npm view "$PW_PACKAGE@$PW_VERSION" --json --registry="$REGISTRY" >"$work/view.json" \
  || fail "npm view failed (above)"
node "$checker" meta "$work/view.json" "$PW_PACKAGE" "$PW_VERSION" >"$work/meta.txt" \
  || { cat "$work/meta.txt"; fail "the release is refused (above)"; }
cat "$work/meta.txt"
if $metadata_only; then
  exit 0
fi

stamp="$(date -u +%Y%m%dT%H%M%SZ)"
# shellcheck source=lib/private-var.sh
source "$here/lib/private-var.sh"
private_var "$repo" || exit 1
mkdir -p "$repo/var/fetch" "$FRONTEND_NPM_CACHE"
out="$repo/var/fetch/playwright-$stamp"
list="$out.txt"
before="$out.before"
mkdir "$before"
cp -p package.json package-lock.json "$before/"
{
  echo "# Playwright, fetched by scripts/fetch-playwright.sh at $stamp (UTC)"
  echo "Node $(node --version), npm $(npm --version), registry $REGISTRY"
  echo
  echo "## The registry's metadata of the pinned release, before the fetch"
  cat "$work/meta.txt"
} >"$list"

state=lock
step "npm install --package-lock-only $PW_PACKAGE@$PW_VERSION"
npm install --package-lock-only --save-dev --save-exact --ignore-scripts --engine-strict \
  --registry="$REGISTRY" "$PW_PACKAGE@$PW_VERSION"
step "checks of the new lock"
if ! node "$checker" lock "$REGISTRY" "$before/package-lock.json" package-lock.json \
  package.json "$PW_PACKAGE" "$PW_VERSION" >"$work/added.txt"; then
  cp -p package-lock.json "$out.refused-lock.json"
  fail "the new lock is refused (above); kept for review as $(rel "$out.refused-lock.json")"
fi
cat "$work/added.txt"
{
  echo
  echo "## npm packages added to app/frontend/package-lock.json"
  echo "(name@version, integrity, URL; nothing else in the lock changed)"
  cat "$work/added.txt"
} >>"$list"

state=install
step "npm ci (the packages, and their tarballs into $(rel "$FRONTEND_NPM_CACHE"))"
npm ci --ignore-scripts --registry="$REGISTRY"
node "$checker" installed "$before/package-lock.json" package-lock.json . >"$work/installed.txt" \
  || { cat "$work/installed.txt"; fail "the installed packages are refused (above)"; }
cat "$work/installed.txt"

step "npx playwright install --dry-run --only-shell chromium"
npx --no -- playwright install --dry-run --only-shell chromium | tee "$work/dry-run.txt"
# Two formats of the browser lines: "browser: NAME version V" (older releases) and, from
# 1.65 at least, "Title V (playwright NAME vREVISION)" (seen 2026-11-14 with 1.65.1).
mapfile -t browsers < <(sed -n -e 's/^browser: \([^ ]*\).*/\1/p' \
  -e 's/^[^ ].* (playwright \([^ ]*\) v[0-9][0-9]*)$/\1/p' "$work/dry-run.txt")
mapfile -t locations < <(sed -n 's/^ *Install location: *\(.*[^ ]\) *$/\1/p' "$work/dry-run.txt")
((${#browsers[@]})) || fail "the dry run lists no browser: what would be fetched is unknown"
((${#browsers[@]} == ${#locations[@]})) \
  || fail "the dry run lists ${#browsers[@]} browsers but ${#locations[@]} install locations"
shell_dir=""
for i in "${!browsers[@]}"; do
  [[ " ${BROWSERS_ALLOWED[*]} " == *" ${browsers[i]} "* ]] \
    || fail "the dry run lists ${browsers[i]}: only ${BROWSERS_ALLOWED[*]} may be fetched"
  [[ "${locations[i]}" == "$FRONTEND_BROWSERS"/* && "${locations[i]}" != */../* ]] \
    || fail "${browsers[i]} would go to ${locations[i]}, not under $FRONTEND_BROWSERS"
  [[ "${browsers[i]}" != "$SHELL_NAME" ]] || shell_dir="${locations[i]}"
done
[[ -n "$shell_dir" ]] || fail "the dry run does not list $SHELL_NAME"
{
  echo
  echo "## Browsers (npx playwright install --dry-run --only-shell chromium)"
  rel_lines "$work/dry-run.txt"
} >>"$list"

step "npx playwright install --only-shell chromium (into $(rel "$FRONTEND_BROWSERS"))"
env -u PLAYWRIGHT_SKIP_BROWSER_DOWNLOAD npx --no -- playwright install --only-shell chromium \
  2>&1 | tee "$out.install.log"
for location in "${locations[@]}"; do
  [[ -d "$location" ]] || fail "$location was not installed"
done
# Nothing but the dry run's directories, and Playwright's bookkeeping: .links (which
# installation uses which browser) and the lock it takes while installing.
while IFS= read -r -d '' path; do
  [[ "${path##*/}" == .links || "${path##*/}" == __dirlock ]] && continue
  [[ " ${locations[*]} " == *" $path "* ]] || fail "$path was installed but not in the dry run"
done < <(find "$FRONTEND_BROWSERS" -mindepth 1 -maxdepth 1 -print0)
mapfile -t exes < <(find "$shell_dir" -maxdepth 2 -type f -perm -u+x \
  \( -name "${SHELL_EXES[0]}" -o -name "${SHELL_EXES[1]}" \))
((${#exes[@]} == 1)) \
  || fail "not one executable named ${SHELL_EXES[*]} under $shell_dir, but ${#exes[@]}"
{
  echo
  echo "## Downloads (the installer's own lines; the whole output: $(rel "$out.install.log"))"
  grep -E '^Downloading |downloaded to ' "$out.install.log" >"$work/downloads.txt" \
    || echo "(no download line)" >"$work/downloads.txt"
  rel_lines "$work/downloads.txt"
  if grep -q 'missing dependencies' "$out.install.log"; then
    echo "Playwright's host check: libraries missing on this host (see the installer's output)"
  else
    echo "Playwright's host check: no warning"
  fi
} >>"$list"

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
where="in an empty network namespace"
$netns || where="with npm offline only (unshare cannot make a network namespace here)"
export npm_config_offline=true
step "offline checks, $where"
offline npm ci --offline --ignore-scripts
version="$(offline npx --no -- playwright --version)"
echo "$version"
[[ "$version" == "Version $PW_VERSION" ]] \
  || fail "npx playwright --version printed \"$version\", not \"Version $PW_VERSION\""
echo "headless shell: $(rel "${exes[0]}")"

step "the installed browser trees"
names=()
for location in "${locations[@]}"; do
  names+=("${location##*/}")
done
(cd "$FRONTEND_BROWSERS" && find "${names[@]}" -type f -print0 | sort -z | xargs -0r sha256sum) \
  >"$out.sha256"
{
  echo
  echo "## Installed under vendor/ms-playwright/"
  for name in "${names[@]}"; do
    find "$FRONTEND_BROWSERS/$name" -type f -printf '%s\n' \
      | awk -v n="$name" '{ s += $1 } END { printf "%s: %d files, %.0f bytes", n, NR, s }'
    echo ", $(find "$FRONTEND_BROWSERS/$name" -type l | wc -l) symbolic links"
  done
  echo "headless shell: $(rel "${exes[0]}")"
  echo "SHA-256 of every file: $(rel "$out.sha256") (sha256sum -c from vendor/ms-playwright/)"
  echo "SHA-256 of that list: $(sha256sum "$out.sha256" | cut -d' ' -f1)"
  echo "Archives: none kept (Playwright deletes each one once it is unpacked)"
  echo
  echo "## Offline checks, $where"
  echo "npm ci --offline from $(rel "$FRONTEND_NPM_CACHE"): ok"
  echo "npx playwright --version: $version"
  echo
  echo "## Kept for review"
  echo "package.json and package-lock.json before the run: $(rel "$before")/"
} >>"$list"
state=done

step "what was fetched: $(rel "$list")"
cat "$list"
