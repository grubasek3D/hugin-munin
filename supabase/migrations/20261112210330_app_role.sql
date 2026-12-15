-- The app's own database role, and parameter logging off for the whole database as far as
-- the stack allows (user decisions P2 and P3, 2026-11-12; review R6 findings 3 and 8).
-- Static, idempotent: it applies again with the same result.
--
-- hugin_app logs in, owns nothing, is a member of no role, creates nothing, and reaches the
-- four retrieval tables with the least hugin/retrieval/store.py needs; nothing else of the
-- database. No password here or anywhere in the repository: the role is made without one,
-- so it cannot log in until scripts/db-app-password.sh gives it one (persistence.md).

do $$
begin
  if not exists (select from pg_catalog.pg_roles where rolname = 'hugin_app') then
    create role hugin_app login nosuperuser nocreatedb nocreaterole noinherit noreplication
      nobypassrls;
  elsif exists (select from pg_catalog.pg_roles where rolname = 'hugin_app' and rolsuper) then
    raise exception 'role hugin_app exists as a superuser';
  end if;
end
$$;
-- The attributes again, should the role exist with others. The stack's postgres role may
-- not name SUPERUSER in an alter, even to deny it; the block above refuses a superuser.
alter role hugin_app login nocreatedb nocreaterole noinherit noreplication nobypassrls;

-- The schemas: public for the tables, extensions for the vector type and its operator.
grant usage on schema public, extensions to hugin_app;

-- What the store's statements need. A build inserts the index row, its chunks, vectors and
-- canaries; ready and retired are an update of three columns under a row lock (select ...
-- for update needs that update privilege); a delete removes an index row only, and its
-- chunks, vectors and canaries go by the cascade, which runs as the tables' owner. Reads
-- are selects. No truncate, no update of a chunk, vector or canary, no update of an index's
-- spec, no delete of anything but an index row.
grant select, insert, delete on table public.retrieval_index to hugin_app;
grant update (state, n_chunks, built_ms) on table public.retrieval_index to hugin_app;
grant select, insert on table
  public.retrieval_chunk,
  public.retrieval_canary,
  public.retrieval_vec_qwen3_06b
to hugin_app;

-- Row-level security is on for the four tables with no policy for the Data API roles
-- (20261027155149_retrieval_rls). hugin_app is not their owner and does not bypass RLS, so
-- it has a policy of its own: every row, for the commands its grants allow. The API roles
-- still have none.
drop policy if exists hugin_app_all on public.retrieval_index;
create policy hugin_app_all on public.retrieval_index
  for all to hugin_app using (true) with check (true);
drop policy if exists hugin_app_all on public.retrieval_chunk;
create policy hugin_app_all on public.retrieval_chunk
  for all to hugin_app using (true) with check (true);
drop policy if exists hugin_app_all on public.retrieval_canary;
create policy hugin_app_all on public.retrieval_canary
  for all to hugin_app using (true) with check (true);
drop policy if exists hugin_app_all on public.retrieval_vec_qwen3_06b;
create policy hugin_app_all on public.retrieval_vec_qwen3_06b
  for all to hugin_app using (true) with check (true);

-- The app's sessions log no bound value, whatever the server's defaults: the image's
-- auto_explain logs a statement over 10 s with all its parameters (review R6), and it
-- prints the plan with the values inlined whatever its parameter length (a search runs as
-- an unnamed statement, planned with its values; seen on the stack 2026-11-12), so
-- auto_explain is off for the role. hugin_app may not SET the first and third itself; the
-- postgres role may make all four role settings (supautils allows it for these names).
-- The store reads them back at every connection and refuses a session that holds others.
alter role hugin_app set log_parameter_max_length = 0;
alter role hugin_app set log_parameter_max_length_on_error = 0;
alter role hugin_app set auto_explain.log_parameter_max_length = 0;
alter role hugin_app set auto_explain.log_min_duration = -1;

-- Every client of the database (P3). Of the three settings the stack lets its postgres role
-- set this one for a database; for log_parameter_max_length and
-- auto_explain.log_parameter_max_length it answers "permission denied to set parameter"
-- (probed 2026-11-12: supautils allows them on a role, not on a database). The owner role
-- gets them, and auto_explain off, as role settings in 20261112225207_owner_logging.sql.
alter database postgres set log_parameter_max_length_on_error = 0;
