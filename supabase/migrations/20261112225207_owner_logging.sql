-- Parameter logging off for the stack's owner role postgres too, the role of the Supabase
-- CLI and of a human's psql (user decision P3; the user's answer of 2026-11-12, 22:29).
-- Static, idempotent: it applies again with the same result.
--
-- 20261112210330_app_role.sql sets log_parameter_max_length_on_error = 0 for the database,
-- so for every client. The stack refuses its postgres role a database setting for the
-- other two lengths ("permission denied to set parameter") and accepts a role setting
-- (supautils; probed 2026-11-12, one statement at a time, each in a transaction rolled
-- back). auto_explain is switched off for the role as well: it prints a plan with the bound
-- values inlined whatever its parameter length. The role keeps its other settings
-- (search_path). Undo with `alter role postgres reset <name>`.
--
-- Never `alter role all` on this stack: one such statement crashed a backend on
-- 2026-11-12 (signal 11, most likely in supautils).
alter role postgres set log_parameter_max_length = 0;
alter role postgres set auto_explain.log_parameter_max_length = 0;
alter role postgres set auto_explain.log_min_duration = -1;
