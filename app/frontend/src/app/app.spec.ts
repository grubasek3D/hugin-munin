import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';

import {
  CaseDetail,
  CaseSummary,
  ClauseText,
  Fact,
  FactClauses,
  FactList,
  RetrievalRun,
  SourceText,
} from './api-models';
import { App, FACTS_FROM_KEY } from './app';
import { FRAGMENT_CONTEXT } from './explorer-api';

// Invented fixtures, not case text. The API is mocked with Angular's HTTP testing tools.
const CASE_ID = 'case-test';
const RUN_ID = '20261114T050000Z-abc123';
const API = '/api';
const CASE_URL = `${API}/cases/${CASE_ID}`;

// The source text holds a letter outside the BMP before the quote and a decomposed "ó" (o and
// U+0301) inside it, so code points and string indices differ (case 1 holds neither).
const WIDE = '\u{1D538}';
const BEFORE = `Wpis ${WIDE} z dyżuru. Pacjentka zgłasza `;
const QUOTE = 'ból brzucha o 14:20';
const AFTER = `, potem ${WIDE} spokój.`;
const SOURCE_TEXT = BEFORE + QUOTE + AFTER;
const QUOTE_START = [...BEFORE].length;
const QUOTE_END = QUOTE_START + [...QUOTE].length;

const SUMMARY: CaseSummary = {
  case_id: CASE_ID,
  title: 'Przypadek testowy',
  data_origin: 'synthetic',
  data_origin_label: 'a synthetic case: invented from start to end, no real patient',
  language: 'pl',
  n_sources: 2,
  n_facts: 3,
  retrieval_run_id: RUN_ID,
};

const DETAIL: CaseDetail = {
  ...SUMMARY,
  setting: null,
  licence: null,
  author: 'autor testu',
  created: '2026-11-14',
  timezone: 'Europe/Warsaw',
  sources: [
    {
      source_id: 's01',
      source_kind: 'document',
      doc_type: 'nursing_note',
      doc_type_label: 'Notatka pielęgniarska',
      title_as_written: 'Raport dyżuru',
      media_type: 'text/plain',
      rendering: null,
      n_chars: [...SOURCE_TEXT].length,
    },
    {
      source_id: 's02',
      source_kind: 'document',
      doc_type: 'order_sheet',
      doc_type_label: 'Karta zleceń',
      title_as_written: null,
      media_type: 'text/plain',
      rendering: null,
      n_chars: 40,
    },
  ],
};

function fact(id: string, clauseRefs: string[], citations: Fact['citations']): Fact {
  return {
    fact_id: id,
    kind: 'event',
    statement_pl: `Zdanie faktu ${id}.`,
    clause_refs: clauseRefs,
    citations,
    origin: 'key',
    facts_label: 'facts from the key, not from the model',
  };
}

const PAIN = fact(
  'f.001',
  ['PR-01.2'],
  [{ source_id: 's01', char_start: QUOTE_START, char_end: QUOTE_END, quote: QUOTE }],
);
const TWO_SOURCES = fact(
  'f.002',
  ['PR-02.1'],
  [
    { source_id: 's02', char_start: 5, char_end: 10, quote: 'dawka' },
    { source_id: 's01', char_start: QUOTE_START, char_end: QUOTE_END, quote: QUOTE },
  ],
);
const NO_CLAUSE = fact(
  'f.003',
  [],
  [{ source_id: 's01', char_start: QUOTE_START, char_end: QUOTE_END, quote: QUOTE }],
);

const FACTS: FactList = {
  case_id: CASE_ID,
  origin: 'key',
  facts_label: 'facts from the key, not from the model',
  key_author: 'autor testu',
  data_origin_label: SUMMARY.data_origin_label,
  facts: [PAIN, TWO_SOURCES, NO_CLAUSE],
};

const RUN: RetrievalRun = {
  case_id: CASE_ID,
  run_id: RUN_ID,
  created_at: '2026-11-14T05:00:00Z',
  embedder_id: 'embedder-test',
  query_placement: 'cpu',
  variants: ['clause-title_section', 'fixed-64-16'],
  searches: [
    { search: 'exact', ef_search: null },
    { search: 'hnsw', ef_search: 40 },
  ],
  max_k: 5,
  agreement: [],
  freshness: 'checked when the API started',
  retrieval_label: 'clauses from a stored run of the retrieval sheet, not a live search',
  query_source: 'statements of the answer key (the oracle caveat)',
};

function sourceText(sourceId: string, text: string, fragmentStart: number, span: number[]) {
  const nChars = fragmentStart + [...text].length;
  const body: SourceText = {
    case_id: CASE_ID,
    source_id: sourceId,
    n_chars: nChars,
    fragment_start: fragmentStart,
    fragment_end: nChars,
    text,
    highlight: { char_start: span[0], char_end: span[1] },
    data_origin_label: SUMMARY.data_origin_label,
  };
  return body;
}

function clause(id: string, gold: boolean): ClauseText {
  return {
    clause_id: id,
    procedure_code: id.split('.')[0],
    procedure_title: `Procedura ${id.split('.')[0]}`,
    section_heading: 'Sekcja',
    text: `Treść klauzuli ${id}.`,
    gold,
  };
}

/** Clauses of `f.001`: the gold clause at clause rank 1 while the first strict chunk hit is 2. */
function clauses(overrides: Partial<FactClauses> = {}): FactClauses {
  return {
    case_id: CASE_ID,
    fact_id: 'f.001',
    origin: 'key',
    facts_label: 'facts from the key, not from the model',
    run_id: RUN_ID,
    variant: 'clause-title_section',
    search: 'exact',
    ef_search: null,
    k: 5,
    searched: true,
    gold_clause_ids: ['PR-01.2'],
    gold_rank: { chunk_rank: 2, clause_rank: 1, depth: 125 },
    hits: [
      {
        rank: 1,
        doc_code: 'PR-01',
        chunk_no: 3,
        distance: 0.21,
        gold: true,
        clauses: [clause('PR-01.2', true)],
      },
      {
        rank: 2,
        doc_code: 'PR-04',
        chunk_no: 7,
        distance: 0.2345678,
        gold: false,
        clauses: [clause('PR-04.1', false)],
      },
    ],
    retrieval_label: RUN.retrieval_label,
    query_source: RUN.query_source,
    clause_text_source: 'testdata/procedures',
    ...overrides,
  };
}

let fixture: ComponentFixture<App>;
let http: HttpTestingController;

function page(): HTMLElement {
  return fixture.nativeElement as HTMLElement;
}

function text(selector: string): string {
  return page().querySelector(selector)?.textContent?.replace(/\s+/g, ' ').trim() ?? '';
}

/** Let effects, resources and change detection run. */
async function settle(): Promise<void> {
  for (let i = 0; i < 3; i++) {
    TestBed.tick();
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

async function start(config: Record<string, string> = { apiBase: API }): Promise<void> {
  TestBed.configureTestingModule({
    imports: [App],
    providers: [provideHttpClient(), provideHttpClientTesting()],
  });
  http = TestBed.inject(HttpTestingController);
  fixture = TestBed.createComponent(App);
  await settle();
  http.expectOne('config.json').flush(config);
  await settle();
}

async function loadCase(): Promise<void> {
  await start();
  http.expectOne(`${API}/cases`).flush([SUMMARY]);
  await settle();
  http.expectOne(CASE_URL).flush(DETAIL);
  http.expectOne(`${CASE_URL}/facts`).flush(FACTS);
  http.expectOne(`${CASE_URL}/retrieval`).flush(RUN);
  await settle();
}

async function click(factId: string): Promise<void> {
  const button = page().querySelector<HTMLButtonElement>(`button[data-fact-id="${factId}"]`);
  expect(button).not.toBeNull();
  button?.click();
  await settle();
}

function expectSourceText(sourceId: string, start: number, end: number) {
  const request = http.expectOne((r) => r.url === `${CASE_URL}/sources/${sourceId}/text`);
  expect(request.request.method).toBe('GET');
  expect(request.request.params.get('start')).toBe(String(start));
  expect(request.request.params.get('end')).toBe(String(end));
  expect(request.request.params.get('context')).toBe(String(FRAGMENT_CONTEXT));
  return request;
}

function expectClauses(factId: string) {
  return http.expectOne((r) => r.url === `${CASE_URL}/facts/${factId}/clauses`);
}

async function openPain(clauseBody: FactClauses = clauses()): Promise<void> {
  await loadCase();
  await click('f.001');
  expectSourceText('s01', QUOTE_START, QUOTE_END).flush(
    sourceText('s01', SOURCE_TEXT, 0, [QUOTE_START, QUOTE_END]),
  );
  expectClauses('f.001').flush(clauseBody);
  await settle();
}

afterEach(() => {
  http.verify();
});

describe('App (the case explorer)', () => {
  it('announces loading in a status region', async () => {
    await start();
    const status = page().querySelector('[role="status"]');
    expect(status?.getAttribute('aria-live')).toBe('polite');
    expect(status?.textContent).toContain('Wczytywanie przypadku');
    http.expectOne(`${API}/cases`).flush([SUMMARY]);
    await settle();
    http.expectOne(CASE_URL).flush(DETAIL);
    http.expectOne(`${CASE_URL}/facts`).flush(FACTS);
    http.expectOne(`${CASE_URL}/retrieval`).flush(RUN);
    await settle();
    expect(text('[role="status"]')).not.toContain('Wczytywanie');
  });

  it('says the facts come from the key, the case is synthetic, and names the run', async () => {
    await loadCase();
    expect(FACTS_FROM_KEY).toBe('fakty z klucza, nie z modelu');
    expect(text('.page-label--facts')).toBe(FACTS_FROM_KEY);
    expect(text('.facts-label')).toBe(FACTS_FROM_KEY);
    expect(text('.page-label--origin')).toContain('przypadek syntetyczny');
    expect(text('.page-label--run')).toContain(RUN_ID);
    expect(page().querySelectorAll('button[data-fact-id]').length).toBe(3);
    expect(text('button[data-fact-id="f.003"]')).toContain('bez klauzuli w kluczu');
  });

  it('loads the fragment and the clauses of a clicked fact', async () => {
    await loadCase();
    await click('f.001');
    expect(text('[role="status"]')).toContain(
      'Wczytywanie fragmentów źródeł i klauzul dla faktu f.001',
    );
    expectSourceText('s01', QUOTE_START, QUOTE_END).flush(
      sourceText('s01', SOURCE_TEXT, 0, [QUOTE_START, QUOTE_END]),
    );
    const request = expectClauses('f.001');
    expect(request.request.params.get('variant')).toBe('clause-title_section');
    expect(request.request.params.get('search')).toBe('exact');
    expect(request.request.params.has('ef_search')).toBe(false);
    expect(request.request.params.get('k')).toBe('5');
    request.flush(clauses());
    await settle();

    const button = page().querySelector('button[data-fact-id="f.001"]');
    expect(button?.getAttribute('aria-pressed')).toBe('true');
    expect(text('.fact-statement')).toContain('Zdanie faktu f.001.');
    expect(text('.source-fragment__id')).toBe('s01');
    expect(text('.source-fragment__title')).toBe('Raport dyżuru');
    expect(page().querySelectorAll('.clause-ranking__hit').length).toBe(2);
    expect(text('.clause-ranking__run')).toBe(RUN_ID);
    expect(text('.clause-ranking__variant')).toBe('clause-title_section');
    expect(text('.clause-ranking__origin')).toContain('nie z wyszukiwania na żywo');
    expect(text('[role="status"]')).toContain('Fakt f.001: fragmenty źródeł i klauzule wczytane');
    expect(page().querySelector('[role="alert"]')).toBeNull();
  });

  it('marks exactly the quote, counted in code points', async () => {
    await openPain();
    const marks = page().querySelectorAll('.source-fragment__text mark');
    expect(marks.length).toBe(1);
    expect(marks[0].textContent).toBe(QUOTE);
    const shown = page().querySelector('.source-fragment__text')?.textContent;
    expect(shown).toBe(SOURCE_TEXT);
    expect(text('.source-fragment__span')).toContain(`${QUOTE_START}–${QUOTE_END}`);
  });

  it('marks the quote in a fragment that starts inside the text', async () => {
    await loadCase();
    await click('f.001');
    // The API sends the text from code point 3 on; the span stays on the whole text.
    const fragment = [...SOURCE_TEXT].slice(3).join('');
    expectSourceText('s01', QUOTE_START, QUOTE_END).flush(
      sourceText('s01', fragment, 3, [QUOTE_START, QUOTE_END]),
    );
    expectClauses('f.001').flush(clauses());
    await settle();
    expect(text('.source-fragment__text mark')).toBe(QUOTE.replace(/\s+/g, ' '));
    expect(page().querySelector('.source-fragment__text mark')?.textContent).toBe(QUOTE);
    expect(text('.source-fragment__cut')).toBe('[…]');
  });

  it('shows a fragment per citation, in the key order', async () => {
    await loadCase();
    await click('f.002');
    expectSourceText('s02', 5, 10).flush(sourceText('s02', 'Lek: dawka 5 mg', 0, [5, 10]));
    expectSourceText('s01', QUOTE_START, QUOTE_END).flush(
      sourceText('s01', SOURCE_TEXT, 0, [QUOTE_START, QUOTE_END]),
    );
    expectClauses('f.002').flush(clauses({ fact_id: 'f.002', gold_clause_ids: ['PR-02.1'] }));
    await settle();
    const ids = [...page().querySelectorAll('.source-fragment__id')].map((e) => e.textContent);
    expect(ids).toEqual(['s02', 's01']);
    const marks = [...page().querySelectorAll('.source-fragment__text mark')];
    expect(marks.map((m) => m.textContent)).toEqual(['dawka', QUOTE]);
  });

  it('shows the fragments of the fact clicked last', async () => {
    await openPain();
    await click('f.002');
    expectSourceText('s02', 5, 10).flush(sourceText('s02', 'Lek: dawka 5 mg', 0, [5, 10]));
    expectSourceText('s01', QUOTE_START, QUOTE_END).flush(
      sourceText('s01', SOURCE_TEXT, 0, [QUOTE_START, QUOTE_END]),
    );
    expectClauses('f.002').flush(clauses({ fact_id: 'f.002', gold_clause_ids: ['PR-02.1'] }));
    await settle();
    const pressed = page().querySelectorAll('button[aria-pressed="true"]');
    expect([...pressed].map((b) => b.getAttribute('data-fact-id'))).toEqual(['f.002']);
    expect(text('.fact-statement')).toContain('Zdanie faktu f.002.');
    const marks = [...page().querySelectorAll('.source-fragment__text mark')];
    expect(marks.map((m) => m.textContent)).toEqual(['dawka', QUOTE]);
    expect(text('.clause-ranking__gold-ids')).toContain('PR-02.1');
  });

  it('says so when the marked text is not the key quote', async () => {
    await loadCase();
    await click('f.001');
    // A span one code point short: the mark no longer matches the citation's quote.
    expectSourceText('s01', QUOTE_START, QUOTE_END).flush(
      sourceText('s01', SOURCE_TEXT, 0, [QUOTE_START, QUOTE_END - 1]),
    );
    expectClauses('f.001').flush(clauses());
    await settle();
    expect(text('.source-fragment__problem')).toContain('różni się od cytatu klucza');
    expect(page().querySelector('.source-fragment__problem')?.getAttribute('role')).toBe('alert');
  });

  it('marks the gold clause and labels both ranks with their rules', async () => {
    await openPain();
    const gold = page().querySelectorAll('.clause--gold');
    expect(gold.length).toBe(1);
    expect(gold[0].querySelector('.clause__id')?.textContent).toBe('PR-01.2');
    expect(gold[0].textContent).toContain('złota klauzula klucza');
    const other = page().querySelectorAll('.clause:not(.clause--gold)');
    expect(other.length).toBe(1);
    expect(other[0].textContent).not.toContain('złota');
    expect(page().querySelectorAll('.clause-ranking__hit--gold').length).toBe(1);
    expect(text('.clause-ranking__gold-ids')).toContain('PR-01.2');
    expect(text('.clause-ranking__hit')).toContain('odległość 0.2100');

    // Two ranks, two rules: clause rank 1 while the first strict chunk hit is at 2.
    const terms = [...page().querySelectorAll('.clause-ranking__ranks dt')];
    expect(terms.map((t) => t.textContent?.trim())).toEqual([
      'Ranga klauzuli',
      'Ranga fragmentu (ścisła)',
    ]);
    expect(terms[0].getAttribute('title')).toContain('wśród różnych klauzul');
    expect(terms[1].getAttribute('title')).toContain('co najmniej połowę');
    expect(text('.clause-ranking__clause-rank')).toBe('1');
    expect(text('.clause-ranking__chunk-rank')).toBe('2');
    expect(text('.clause-ranking__rules')).toContain('głębokości 125');
    expect(page().querySelector('.clause-ranking__missed')).toBeNull();
  });

  it('shows a gold clause outside the top k as missed, with its rank', async () => {
    const missed = clauses({
      gold_rank: { chunk_rank: 12, clause_rank: 9, depth: 125 },
      hits: clauses().hits.map((hit) => ({
        ...hit,
        gold: false,
        clauses: hit.clauses.map((c) => ({ ...c, gold: false })),
      })),
    });
    await openPain(missed);
    expect(text('.clause-ranking__missed')).toContain(
      'Złota klauzula poza top 5: ranga klauzuli 9',
    );
    expect(text('.clause-ranking__clause-rank')).toBe('9');
    expect(text('.clause-ranking__chunk-rank')).toBe('12');
    expect(page().querySelectorAll('.clause--gold').length).toBe(0);
    expect(page().querySelectorAll('.clause-ranking__hit').length).toBe(2);
  });

  it('shows a gold clause not found within the depth as missed', async () => {
    await openPain(clauses({ gold_rank: { chunk_rank: null, clause_rank: null, depth: 125 } }));
    expect(text('.clause-ranking__missed')).toContain('nie znaleziona do głębokości 125');
    expect(text('.clause-ranking__clause-rank')).toBe('brak');
  });

  it('says a fact without a gold clause was not searched', async () => {
    await loadCase();
    await click('f.003');
    expectSourceText('s01', QUOTE_START, QUOTE_END).flush(
      sourceText('s01', SOURCE_TEXT, 0, [QUOTE_START, QUOTE_END]),
    );
    expectClauses('f.003').flush(
      clauses({
        fact_id: 'f.003',
        searched: false,
        gold_clause_ids: [],
        gold_rank: null,
        hits: [],
      }),
    );
    await settle();
    expect(text('.clause-ranking__not-searched')).toContain('nie wyszukiwał');
    expect(page().querySelector('.clause-ranking__missed')).toBeNull();
  });

  it('asks the run again for another variant and search', async () => {
    await openPain();
    const variant = page().querySelector<HTMLSelectElement>('#variant-select');
    expect(page().querySelector('label[for="variant-select"]')?.textContent).toBe(
      'Wariant indeksu',
    );
    expect(page().querySelector('label[for="search-select"]')?.textContent).toBe('Wyszukiwanie');
    if (variant === null) throw new Error('no variant select');
    variant.value = 'fixed-64-16';
    variant.dispatchEvent(new Event('change'));
    await settle();
    const byVariant = expectClauses('f.001');
    expect(byVariant.request.params.get('variant')).toBe('fixed-64-16');
    byVariant.flush(clauses({ variant: 'fixed-64-16' }));
    await settle();
    expect(text('.clause-ranking__variant')).toBe('fixed-64-16');

    const search = page().querySelector<HTMLSelectElement>('#search-select');
    if (search === null) throw new Error('no search select');
    search.value = 'hnsw:40';
    search.dispatchEvent(new Event('change'));
    await settle();
    const bySearch = expectClauses('f.001');
    expect(bySearch.request.params.get('search')).toBe('hnsw');
    expect(bySearch.request.params.get('ef_search')).toBe('40');
    bySearch.flush(clauses({ variant: 'fixed-64-16', search: 'hnsw', ef_search: 40 }));
    await settle();
    expect(text('.clause-ranking__origin')).toContain('HNSW, ef_search 40');
  });

  it('shows an API error in an alert', async () => {
    await start();
    http
      .expectOne(`${API}/cases`)
      .flush({ detail: 'no such case' }, { status: 404, statusText: 'Not Found' });
    await settle();
    const alert = page().querySelector('[role="alert"]');
    expect(alert).not.toBeNull();
    expect(alert?.textContent).toContain('API: HTTP 404 — no such case');
    expect(page().querySelector('main')).toBeNull();
  });

  it('shows a failed clause request in an alert and keeps the fragment', async () => {
    await loadCase();
    await click('f.001');
    expectSourceText('s01', QUOTE_START, QUOTE_END).flush(
      sourceText('s01', SOURCE_TEXT, 0, [QUOTE_START, QUOTE_END]),
    );
    expectClauses('f.001').flush(
      { detail: [{ msg: 'bad' }] },
      { status: 422, statusText: 'Unprocessable Content' },
    );
    await settle();
    expect(text('[role="alert"]')).toContain('API: HTTP 422 — nieprawidłowe zapytanie');
    expect(page().querySelector('.source-fragment__text mark')?.textContent).toBe(QUOTE);
  });

  it('refuses a config that points the API at another origin', async () => {
    await start({ apiBase: 'http://elsewhere.example/api' });
    expect(text('[role="alert"]')).toContain('config.json: apiBase must be a path on this origin');
  });

  it('adds no style element and no inline style (the page policy allows none)', async () => {
    await openPain();
    expect(document.querySelectorAll('style').length).toBe(0);
    expect(page().querySelectorAll('[style]').length).toBe(0);
  });
});
