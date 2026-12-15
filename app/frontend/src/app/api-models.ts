/**
 * The explorer API's answers, kept in step with the backend's pydantic models
 * (app/backend/hugin/api/models.py). Offsets are code points on a source's whole rendered text,
 * half-open, as the key's citations count them (see code-points.ts for the conversion).
 */

export interface CaseSummary {
  case_id: string;
  title: string | null;
  data_origin: string;
  data_origin_label: string;
  language: string;
  n_sources: number;
  n_facts: number;
  retrieval_run_id: string;
}

export interface SourceSummary {
  source_id: string;
  source_kind: string;
  doc_type: string;
  doc_type_label: string | null;
  title_as_written: string | null;
  media_type: string;
  rendering: string | null;
  n_chars: number;
}

export interface CaseDetail extends CaseSummary {
  setting: string | null;
  licence: string | null;
  author: string;
  created: string;
  timezone: string;
  sources: SourceSummary[];
}

export interface Span {
  char_start: number;
  char_end: number;
}

export interface SourceText {
  case_id: string;
  source_id: string;
  n_chars: number;
  fragment_start: number;
  fragment_end: number;
  text: string;
  highlight: Span | null;
  data_origin_label: string;
}

export interface Citation {
  source_id: string;
  char_start: number;
  char_end: number;
  quote: string;
}

export interface Fact {
  fact_id: string;
  kind: string;
  statement_pl: string;
  clause_refs: string[];
  citations: Citation[];
  origin: 'key';
  facts_label: string;
}

export interface FactList {
  case_id: string;
  origin: 'key';
  facts_label: string;
  key_author: string;
  data_origin_label: string;
  facts: Fact[];
}

export interface ClauseText {
  clause_id: string;
  procedure_code: string;
  procedure_title: string;
  section_heading: string;
  text: string;
  gold: boolean;
}

export interface RankedHit {
  rank: number;
  doc_code: string;
  chunk_no: number;
  distance: number;
  gold: boolean;
  clauses: ClauseText[];
}

/** Where the run found the key's first gold clause; null when not within the search's depth. */
export interface GoldRank {
  chunk_rank: number | null;
  clause_rank: number | null;
  depth: number;
}

export type SearchKind = 'exact' | 'hnsw';

export interface FactClauses {
  case_id: string;
  fact_id: string;
  origin: 'key';
  facts_label: string;
  run_id: string;
  variant: string;
  search: SearchKind;
  ef_search: number | null;
  k: number;
  searched: boolean;
  gold_clause_ids: string[];
  gold_rank: GoldRank | null;
  hits: RankedHit[];
  retrieval_label: string;
  query_source: string;
  clause_text_source: string;
}

export interface SearchOption {
  search: SearchKind;
  ef_search: number | null;
}

export interface AgreementEntry {
  index_id: string;
  variant: string;
  build_placement: string;
  check_placement: string;
  min_cosine: number;
  level: number;
  passed: boolean;
}

export interface RetrievalRun {
  case_id: string;
  run_id: string;
  created_at: string;
  embedder_id: string;
  query_placement: string;
  variants: string[];
  searches: SearchOption[];
  max_k: number;
  agreement: AgreementEntry[];
  freshness: string;
  retrieval_label: string;
  query_source: string;
}
