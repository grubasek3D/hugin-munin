-- Retrieval of procedure fragments (package 1.6, step 5; design note tech/retrieval-v1.md section 5).
-- Layout decided 2026-10-27: an index table and a chunk table shared by every embedder, then
-- one vector table per embedder with its own HNSW index. Static: a new embedder is a new
-- block in a new migration, never DDL from the app. Idempotent: every object "if not exists".
--
-- What is stored: procedure text (synthetic, case-independent) and its vectors. Nothing here
-- holds a query: a query is derived from a case and lives only in the call log.
--
-- The vector type and its operator class live in the extensions schema (20261021220242), so
-- both are written schema-qualified and nothing depends on the role's search path.

create table if not exists public.retrieval_index (
  index_id       uuid primary key default gen_random_uuid(),
  embedder_id    text not null,
  compat_hash    text not null check (compat_hash ~ '^[0-9a-f]{64}$'),
  -- the embedder's identity fields as hashed into compat_hash
  identity       jsonb not null check (jsonb_typeof(identity) = 'object'),
  -- recorded with the index, not part of compat_hash
  query_prefix   text not null,
  chunker        text not null check (chunker in ('clause', 'fixed')),
  -- {"context": "title_section"}, {"size": 128, "overlap": 32}
  chunker_params jsonb not null check (jsonb_typeof(chunker_params) = 'object'),
  -- the procedure files as read
  corpus_sha256  text not null check (corpus_sha256 ~ '^[0-9a-f]{64}$'),
  placement      text not null check (placement in ('cpu', 'gpu')),
  -- the server's build string, threads
  engine         jsonb not null check (jsonb_typeof(engine) = 'object'),
  dims           integer not null check (dims > 0),
  n_chunks       integer check (n_chunks > 0),
  state          text not null default 'building'
                 check (state in ('building', 'ready', 'retired')),
  built_ms       integer check (built_ms >= 0),
  created_at     timestamptz not null default now(),
  -- a ready index has its chunks counted
  check (state <> 'ready' or n_chunks is not null)
);

-- A chunk is keyed by its own identity: the chunkers number chunks from 0 within one
-- document (hugin/retrieval/chunks.py), so the document is part of the key.
create table if not exists public.retrieval_chunk (
  index_id     uuid not null references public.retrieval_index on delete cascade,
  doc_code     text not null,
  chunk_no     integer not null check (chunk_no >= 0),
  -- ids of the clauses the chunk overlaps, in order
  clause_ids   text[] not null check (cardinality(clause_ids) > 0),
  -- code points in the normalised file text (NFC, \n)
  char_start   integer not null check (char_start >= 0),
  char_end     integer not null,
  -- counted on the embedded text with this embedder's tokenizer
  n_tokens     integer not null check (n_tokens > 0),
  -- the verbatim slice of the file
  text         text not null,
  -- SHA-256 of the exact string sent to the embedder, prefix included
  embed_sha256 text not null check (embed_sha256 ~ '^[0-9a-f]{64}$'),
  primary key (index_id, doc_code, chunk_no),
  check (char_end > char_start)
);

-- The vectors of the canary texts from the building placement, for the agreement check
-- (retrieval-v1 section 4.6). Compared by number and text hash, never searched, so the
-- column takes any dimension; the store checks it against the index's dims.
create table if not exists public.retrieval_canary (
  index_id    uuid not null references public.retrieval_index on delete cascade,
  text_no     integer not null check (text_no >= 0),
  text_sha256 text not null check (text_sha256 ~ '^[0-9a-f]{64}$'),
  embedding   extensions.vector not null,
  primary key (index_id, text_no)
);

-- Qwen3-Embedding-0.6B, 1 024 dimensions (registry id qwen3-embedding-0.6b).
create table if not exists public.retrieval_vec_qwen3_06b (
  index_id  uuid not null,
  doc_code  text not null,
  chunk_no  integer not null,
  embedding extensions.vector(1024) not null,
  primary key (index_id, doc_code, chunk_no),
  foreign key (index_id, doc_code, chunk_no)
    references public.retrieval_chunk on delete cascade
);
-- Cosine distance; m and ef_construction are pgvector's defaults, written down to be swept.
create index if not exists retrieval_vec_qwen3_06b_hnsw
  on public.retrieval_vec_qwen3_06b
  using hnsw (embedding extensions.vector_cosine_ops)
  with (m = 16, ef_construction = 64);

-- The app reaches these tables over Postgres as their owner, never through the Data API.
-- Supabase grants every new table in public to the API roles; take that back.
revoke all on table
  public.retrieval_index,
  public.retrieval_chunk,
  public.retrieval_canary,
  public.retrieval_vec_qwen3_06b
from anon, authenticated, service_role;
