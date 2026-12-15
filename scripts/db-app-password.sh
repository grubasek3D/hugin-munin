#!/usr/bin/env bash
# Give the app's database role hugin_app a new random password and write the app's
# HUGIN_DATABASE_URL line into app/backend/.env (migration *_app_role.sql, persistence.md).
#
#   scripts/db-app-password.sh [--env-file PATH]
#
# The stack must be up. The owner URL comes from the Supabase CLI for this run only
# (lib/db-admin-url.sh); the new password reaches the server only as a SCRAM verifier, in a
# statement it does not log, and is never printed (hugin.retrieval.app_role). The line is
# replaced in place or appended, every other line kept, the file mode 600; a file others
# can read is refused. The old URL stops working. The allow-list is the app's, from the
# same file: HUGIN_EGRESS_ALLOW must hold 127.0.0.1:54622.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
# shellcheck source=lib/db-admin-url.sh
source "$here/lib/db-admin-url.sh"

url="$(db_admin_url "$repo")" || exit 2
cd "$repo/app/backend"
HUGIN_ADMIN_DATABASE_URL="$url" exec .venv/bin/python -m hugin.retrieval.app_role "$@"
