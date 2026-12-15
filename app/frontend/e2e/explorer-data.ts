import type { APIRequestContext } from '@playwright/test';

import type {
  CaseDetail,
  CaseSummary,
  Fact,
  FactClauses,
  FactList,
  RetrievalRun,
} from '../src/app/api-models';

/**
 * What the tests expect, read from the API the page reads (the same `/api` paths, asked by the
 * test runner, not by the page): the case, the key's facts with their citations and quotes,
 * and the stored retrieval run. The API's answers are checked against the key and the run by
 * the backend's tests (tests/test_api.py) and by scripts/check-explorer-api.sh; these tests
 * check that the page in a real browser shows what the API sends.
 */
export interface Explorer {
  readonly detail: CaseDetail;
  readonly facts: Fact[];
  readonly run: RetrievalRun;
  /** The variant and search the page shows first: the run's first variant, exact search. */
  readonly variant: string;
}

async function getJson<T>(request: APIRequestContext, path: string): Promise<T> {
  const response = await request.get(`/api${path}`);
  if (!response.ok()) {
    throw new Error(`GET /api${path}: ${response.status()}`);
  }
  return (await response.json()) as T;
}

export async function readExplorer(request: APIRequestContext): Promise<Explorer> {
  const cases = await getJson<CaseSummary[]>(request, '/cases');
  if (cases.length !== 1) {
    throw new Error(`the API serves ${cases.length} cases, the page shows one`);
  }
  const id = encodeURIComponent(cases[0].case_id);
  const detail = await getJson<CaseDetail>(request, `/cases/${id}`);
  const facts = await getJson<FactList>(request, `/cases/${id}/facts`);
  const run = await getJson<RetrievalRun>(request, `/cases/${id}/retrieval`);
  if (run.variants.length === 0) {
    throw new Error('the stored run has no variant');
  }
  return { detail, facts: facts.facts, run, variant: run.variants[0] };
}

/** The top-k clauses of a fact in the variant and search the page shows first. */
export function readClauses(
  request: APIRequestContext,
  explorer: Explorer,
  fact: Fact,
): Promise<FactClauses> {
  const id = encodeURIComponent(explorer.detail.case_id);
  const query = new URLSearchParams({
    variant: explorer.variant,
    search: 'exact',
    k: String(explorer.run.max_k),
  });
  return getJson<FactClauses>(
    request,
    `/cases/${id}/facts/${encodeURIComponent(fact.fact_id)}/clauses?${query.toString()}`,
  );
}

/**
 * The first fact (in the key's order) whose clauses match `wanted`, with its clauses; an
 * error naming what was looked for when no fact matches.
 */
export async function findFact(
  request: APIRequestContext,
  explorer: Explorer,
  what: string,
  wanted: (fact: Fact, clauses: FactClauses) => boolean,
): Promise<{ fact: Fact; clauses: FactClauses }> {
  for (const fact of explorer.facts) {
    const clauses = await readClauses(request, explorer, fact);
    if (wanted(fact, clauses)) {
      return { fact, clauses };
    }
  }
  throw new Error(`no fact of the key is ${what} in run ${explorer.run.run_id}`);
}
