-- pgvector for the retrieval of procedure fragments (package 0.7; HNSW indexes come in
-- phase 1). In the extensions schema, as Supabase keeps its extensions, not in public.
create extension if not exists vector with schema extensions;
