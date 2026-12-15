-- Row-level security on the retrieval tables (review R6, 2026-10-27): a second guard beside
-- the revokes of 20261027140529_retrieval. Supabase's default privileges grant every new
-- table in public to the Data API roles; should a grant come back, RLS with no policy still
-- gives anon and authenticated no row to read or change. service_role bypasses RLS by its
-- role attribute, so for it the revoke remains the only guard. The app connects as the
-- tables' owner, which RLS does not bind (not forced), so the store is unaffected.
-- No policy, on purpose. Idempotent: enabling RLS where it is on changes nothing.

alter table public.retrieval_index enable row level security;
alter table public.retrieval_chunk enable row level security;
alter table public.retrieval_canary enable row level security;
alter table public.retrieval_vec_qwen3_06b enable row level security;
