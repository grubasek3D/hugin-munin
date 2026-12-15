-- Orchestration probe, candidate 2, Burr (shape D.2 of the synthesis).
-- Applied only by tools/dbadmin.py, as the stack's owner, in one transaction with
-- search_path set to the candidate's own schema orch_probe_burr: never to public, never by
-- the Supabase CLI. Static; the schema is dropped and made again at every run.
--
-- One row per persisted step, written by our persister (harness/cand_burr.py), never by
-- one of Burr's: hugin_probe_burr may only append and read, and Burr's initialize() runs no
-- DDL. hugin_probe_forger, the state read-back probe's attacker, may rewrite the state.

create table probe_burr_step (
  partition_key text not null,
  app_id        text not null,
  sequence_id   integer not null,
  position      text not null,
  status        text not null check (status in ('completed', 'failed')),
  state         jsonb not null,
  created_at    timestamptz not null default now(),
  primary key (partition_key, app_id, sequence_id, position)
);

revoke all on probe_burr_step from public;
do $$
declare
  api_role text;
begin
  foreach api_role in array array['anon', 'authenticated', 'service_role'] loop
    if exists (select from pg_catalog.pg_roles where rolname = api_role) then
      execute format('revoke all on probe_burr_step from %I', api_role);
    end if;
  end loop;
end
$$;
alter table probe_burr_step enable row level security;

grant select, insert on probe_burr_step to hugin_probe_burr;
create policy probe_app on probe_burr_step
  for all to hugin_probe_burr using (true) with check (true);

grant select, update (state) on probe_burr_step to hugin_probe_forger;
create policy probe_forger on probe_burr_step
  for all to hugin_probe_forger using (true) with check (true);
