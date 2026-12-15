#!/usr/bin/env bash
# The retrieval store's integration tests, in the app's jail (persistence.md):
#
#   scripts/test-retrieval-store.sh [PYTEST ARGS...]
#
# The store runs as the app role (HUGIN_DATABASE_URL, from app/backend/.env or the caller's
# environment); the scratch schemas, the migrations applied to them and the checks only the
# owner can make use the stack's owner URL, which this takes from the Supabase CLI for this
# run only (lib/db-admin-url.sh) and the jail passes in as HUGIN_ADMIN_DATABASE_URL.
set -euo pipefail

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd "$here/.." && pwd)"
# shellcheck source=lib/db-admin-url.sh
source "$here/lib/db-admin-url.sh"

url="$(db_admin_url "$repo")" || exit 2
cd "$repo/app/backend"
HUGIN_ADMIN_DATABASE_URL="$url" exec ../../deploy/devbox/hugin-jail .venv/bin/pytest \
  -m integration tests/test_retrieval_store.py "$@"
