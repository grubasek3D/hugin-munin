-- Orchestration probe, candidate 5, LangChain's idiomatic path (LangGraph's checkpointer underneath), on langgraph-checkpoint-postgres 3.2.1.
-- Applied only by tools/dbadmin.py, as the stack's owner, in one transaction with
-- search_path set to the candidate's own schema orch_probe_langchain: never to public, never by
-- the Supabase CLI. Static; the schema is dropped and made again at every run.
--
-- The checkpointer's four tables, made by us so that AsyncPostgresSaver.setup() is never
-- called. Between the markers: MIGRATIONS[0..9] of the library's postgres/base.py as
-- released, with CONCURRENTLY dropped from the three indexes (the tables are new and empty
-- here, and a concurrent index cannot be built inside a transaction). tools/lgddl.py
-- compares the block with the installed library, statement by statement, before a run
-- (run.sh stops on a difference); lgddl.py --print shows the library's form after a bump.
-- The ten versions are recorded as setup() would, so a stray setup() changes nothing.
--
-- hugin_probe_langchain gets what the saver's statements need at run time and nothing more:
-- read and append everywhere, the upserts' columns of checkpoints and checkpoint_writes;
-- no delete (adelete_thread and prune are not used), no DDL, and nothing at all on
-- checkpoint_migrations, which the runtime is said never to read (synthesis 1.2).
-- hugin_probe_forger, the state read-back probe's attacker, may rewrite a blob.

-- BEGIN MIGRATIONS
CREATE TABLE IF NOT EXISTS checkpoint_migrations (
    v INTEGER PRIMARY KEY
);
CREATE TABLE IF NOT EXISTS checkpoints (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    parent_checkpoint_id TEXT,
    type TEXT,
    checkpoint JSONB NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}',
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
);
CREATE TABLE IF NOT EXISTS checkpoint_blobs (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL,
    version TEXT NOT NULL,
    type TEXT NOT NULL,
    blob BYTEA,
    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
);
CREATE TABLE IF NOT EXISTS checkpoint_writes (
    thread_id TEXT NOT NULL,
    checkpoint_ns TEXT NOT NULL DEFAULT '',
    checkpoint_id TEXT NOT NULL,
    task_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    channel TEXT NOT NULL,
    type TEXT,
    blob BYTEA NOT NULL,
    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
);
ALTER TABLE checkpoint_blobs ALTER COLUMN blob DROP not null;
SELECT 1;
CREATE INDEX IF NOT EXISTS checkpoints_thread_id_idx ON checkpoints(thread_id);
CREATE INDEX IF NOT EXISTS checkpoint_blobs_thread_id_idx ON checkpoint_blobs(thread_id);
CREATE INDEX IF NOT EXISTS checkpoint_writes_thread_id_idx ON checkpoint_writes(thread_id);
ALTER TABLE checkpoint_writes ADD COLUMN IF NOT EXISTS task_path TEXT NOT NULL DEFAULT '';
-- END MIGRATIONS

insert into checkpoint_migrations (v) select generate_series(0, 9);

revoke all on checkpoint_migrations, checkpoints, checkpoint_blobs, checkpoint_writes
  from public;
do $$
declare
  api_role text;
begin
  foreach api_role in array array['anon', 'authenticated', 'service_role'] loop
    if exists (select from pg_catalog.pg_roles where rolname = api_role) then
      execute format(
        'revoke all on checkpoint_migrations, checkpoints, checkpoint_blobs,'
        ' checkpoint_writes from %I', api_role);
    end if;
  end loop;
end
$$;
alter table checkpoint_migrations enable row level security;
alter table checkpoints enable row level security;
alter table checkpoint_blobs enable row level security;
alter table checkpoint_writes enable row level security;

grant select, insert on checkpoints, checkpoint_blobs, checkpoint_writes to hugin_probe_langchain;
grant update (checkpoint, metadata) on checkpoints to hugin_probe_langchain;
grant update (channel, type, blob) on checkpoint_writes to hugin_probe_langchain;
create policy probe_app on checkpoints
  for all to hugin_probe_langchain using (true) with check (true);
create policy probe_app on checkpoint_blobs
  for all to hugin_probe_langchain using (true) with check (true);
create policy probe_app on checkpoint_writes
  for all to hugin_probe_langchain using (true) with check (true);

grant select, update (blob) on checkpoint_blobs to hugin_probe_forger;
create policy probe_forger on checkpoint_blobs
  for all to hugin_probe_forger using (true) with check (true);
