# shellcheck shell=bash
# The hugin_poc stack's owner URL (role postgres; user, password and database are the
# Supabase CLI's fixed local defaults), as the pinned CLI prints it, for one command's
# environment as HUGIN_ADMIN_DATABASE_URL. Never written to a file or printed; the app never
# reads it (persistence.md). Sourced by db-app-password.sh and test-retrieval-store.sh.
#
#   url="$(db_admin_url "$repo")" || exit 1

db_admin_url() {
  local repo="$1" url
  url="$("$repo/tools/supabase/supabase" status -o env 2>/dev/null \
    | sed -n 's/^DB_URL="\(.*\)"$/\1/p')" || true
  # Only this stack's Postgres on loopback: never another stack's port.
  if [[ ! "$url" =~ ^postgresql://postgres:[^@]+@127\.0\.0\.1:54622/postgres$ ]]; then
    echo "the hugin_poc database URL was not found: is the stack up" \
      "(scripts/supabase-up.sh)?" >&2
    return 1
  fi
  printf '%s' "$url"
}
