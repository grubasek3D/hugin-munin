-- Orchestration probe, candidate 1, plain Python (shape D.1 of the synthesis).
-- Applied only by tools/dbadmin.py, as the stack's owner, in one transaction with
-- search_path set to the candidate's own schema orch_probe_plain: never to public, never by
-- the Supabase CLI (this file is not under supabase/migrations/). Static; the schema is
-- dropped and made again at every run.
--
-- hugin_probe_plain reads and appends, and moves a session's status, step, state and
-- version; nothing else, no DDL. hugin_probe_forger, the state read-back probe's attacker,
-- may read the sessions and rewrite their state.

create table probe_session (
  id         text primary key,
  status     text not null check (status in ('running', 'waiting', 'done', 'failed')),
  step       text not null,
  state      jsonb not null,
  version    integer not null default 0,
  updated_at timestamptz not null default now()
);

create table probe_event (
  session_id text not null references probe_session (id),
  seq        integer not null,
  kind       text not null check (kind in ('question', 'answer', 'check')),
  payload    jsonb not null,
  created_at timestamptz not null default now(),
  primary key (session_id, seq)
);

revoke all on probe_session, probe_event from public;
do $$
declare
  api_role text;
begin
  foreach api_role in array array['anon', 'authenticated', 'service_role'] loop
    if exists (select from pg_catalog.pg_roles where rolname = api_role) then
      execute format('revoke all on probe_session, probe_event from %I', api_role);
    end if;
  end loop;
end
$$;
alter table probe_session enable row level security;
alter table probe_event enable row level security;

grant select, insert on probe_session, probe_event to hugin_probe_plain;
-- select ... for update needs the update privilege too.
grant update (status, step, state, version, updated_at) on probe_session to hugin_probe_plain;
create policy probe_app on probe_session
  for all to hugin_probe_plain using (true) with check (true);
create policy probe_app on probe_event
  for all to hugin_probe_plain using (true) with check (true);

grant select, update (state) on probe_session to hugin_probe_forger;
create policy probe_forger on probe_session
  for all to hugin_probe_forger using (true) with check (true);
