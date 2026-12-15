-- Orchestration probe, candidate 3, LlamaIndex Workflows (shape D.3 of the synthesis, made
-- durable with the library's documented checkpoint loop).
-- Applied only by tools/dbadmin.py, as the stack's owner, in one transaction with
-- search_path set to the candidate's own schema orch_probe_llamaindex: never to public,
-- never by the Supabase CLI. Static; the schema is dropped and made again at every run.
--
-- One row per snapshot (Context.to_dict(), the library's internal structure).
-- hugin_probe_llamaindex may only append and read. hugin_probe_forger, the state
-- read-back probe's attacker, may rewrite a snapshot.

create table probe_snapshot (
  session_id text not null,
  seq        integer not null,
  status     text not null check (status in ('running', 'waiting', 'done')),
  snapshot   jsonb not null,
  created_at timestamptz not null default now(),
  primary key (session_id, seq)
);

revoke all on probe_snapshot from public;
do $$
declare
  api_role text;
begin
  foreach api_role in array array['anon', 'authenticated', 'service_role'] loop
    if exists (select from pg_catalog.pg_roles where rolname = api_role) then
      execute format('revoke all on probe_snapshot from %I', api_role);
    end if;
  end loop;
end
$$;
alter table probe_snapshot enable row level security;

grant select, insert on probe_snapshot to hugin_probe_llamaindex;
create policy probe_app on probe_snapshot
  for all to hugin_probe_llamaindex using (true) with check (true);

grant select, update (snapshot) on probe_snapshot to hugin_probe_forger;
create policy probe_forger on probe_snapshot
  for all to hugin_probe_forger using (true) with check (true);
