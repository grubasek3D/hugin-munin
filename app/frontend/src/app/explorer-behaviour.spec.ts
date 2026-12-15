import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';

import {
  CaseDetail,
  CaseSummary,
  Fact,
  FactClauses,
  FactList,
  RetrievalRun,
  SourceText,
} from './api-models';
import { App } from './app';
import { splitAtSpan } from './code-points';

// Black-box tests of the explorer view against the user's brief (item 5): races, the console,
// quotes at the edges of a fragment and text before the quote outside the BMP. Invented text.
const CASE_ID = 'case-t';
const RUN_ID = '20261114T050000Z-zzz999';
const CASE_URL = `/api/cases/${CASE_ID}`;
const MARKER_TEXT = 'unikalny znacznik tekstu przypadku';

const WIDE = '\u{1F9EA}'; // outside the BMP
const COMBINED = 'ę́'; // letter plus two combining marks

function cp(text: string): number {
  return [...text].length;
}

const SUMMARY: CaseSummary = {
  case_id: CASE_ID,
  title: 'T',
  data_origin: 'synthetic',
  data_origin_label: 'a synthetic case',
  language: 'pl',
  n_sources: 1,
  n_facts: 2,
  retrieval_run_id: RUN_ID,
};
const DETAIL: CaseDetail = {
  ...SUMMARY,
  setting: null,
  licence: null,
  author: 'a',
  created: '2026-11-14',
  timezone: 'Europe/Warsaw',
  sources: [
    {
      source_id: 's01',
      source_kind: 'document',
      doc_type: 'note',
      doc_type_label: 'Notatka',
      title_as_written: null,
      media_type: 'text/plain',
      rendering: null,
      n_chars: 100,
    },
  ],
};

function fact(id: string, start: number, end: number, quote: string): Fact {
  return {
    fact_id: id,
    kind: 'event',
    statement_pl: `Fakt ${id}`,
    clause_refs: ['PR-01.1'],
    citations: [{ source_id: 's01', char_start: start, char_end: end, quote }],
    origin: 'key',
    facts_label: 'facts from the key, not from the model',
  };
}

const RUN: RetrievalRun = {
  case_id: CASE_ID,
  run_id: RUN_ID,
  created_at: '2026-11-14T05:00:00Z',
  embedder_id: 'e',
  query_placement: 'cpu',
  variants: ['v1'],
  searches: [{ search: 'exact', ef_search: null }],
  max_k: 3,
  agreement: [],
  freshness: 'x',
  retrieval_label: 'x',
  query_source: 'x',
};

function clauses(factId: string, label: string, goldRank: number | null, k = 3): FactClauses {
  return {
    case_id: CASE_ID,
    fact_id: factId,
    origin: 'key',
    facts_label: 'x',
    run_id: RUN_ID,
    variant: 'v1',
    search: 'exact',
    ef_search: null,
    k,
    searched: true,
    gold_clause_ids: ['PR-01.1'],
    gold_rank: { chunk_rank: goldRank, clause_rank: goldRank, depth: 50 },
    hits: [
      {
        rank: 1,
        doc_code: 'PR-01',
        chunk_no: 1,
        distance: 0.1,
        gold: false,
        clauses: [
          {
            clause_id: 'PR-09.9',
            procedure_code: 'PR-09',
            procedure_title: label,
            section_heading: 's',
            text: `tekst ${label}`,
            gold: false,
          },
        ],
      },
    ],
    retrieval_label: 'x',
    query_source: 'x',
    clause_text_source: 'x',
  };
}

function fragment(text: string, fragmentStart: number, span: [number, number]): SourceText {
  const end = fragmentStart + cp(text);
  return {
    case_id: CASE_ID,
    source_id: 's01',
    n_chars: end,
    fragment_start: fragmentStart,
    fragment_end: end,
    text,
    highlight: { char_start: span[0], char_end: span[1] },
    data_origin_label: 'x',
  };
}

let fixture: ComponentFixture<App>;
let http: HttpTestingController;

function page(): HTMLElement {
  return fixture.nativeElement as HTMLElement;
}

async function settle(): Promise<void> {
  for (let i = 0; i < 3; i++) {
    TestBed.tick();
    await new Promise((resolve) => setTimeout(resolve, 0));
  }
}

async function load(facts: Fact[]): Promise<void> {
  TestBed.configureTestingModule({
    imports: [App],
    providers: [provideHttpClient(), provideHttpClientTesting()],
  });
  http = TestBed.inject(HttpTestingController);
  fixture = TestBed.createComponent(App);
  await settle();
  http.expectOne('config.json').flush({ apiBase: '/api' });
  await settle();
  http.expectOne('/api/cases').flush([SUMMARY]);
  await settle();
  http.expectOne(CASE_URL).flush(DETAIL);
  const list: FactList = {
    case_id: CASE_ID,
    origin: 'key',
    facts_label: 'x',
    key_author: 'a',
    data_origin_label: 'x',
    facts,
  };
  http.expectOne(`${CASE_URL}/facts`).flush(list);
  http.expectOne(`${CASE_URL}/retrieval`).flush(RUN);
  await settle();
}

function button(id: string): HTMLButtonElement {
  const b = page().querySelector<HTMLButtonElement>(`button[data-fact-id="${id}"]`);
  if (b === null) throw new Error(`no button ${id}`);
  return b;
}

async function click(id: string): Promise<void> {
  button(id).click();
  await settle();
}

function sourceRequests() {
  return http.match((r) => r.url === `${CASE_URL}/sources/s01/text`);
}

afterEach(() => {
  http.verify();
  vi.restoreAllMocks();
});

describe('highlight at the edges and after wide text', () => {
  // [text before quote, quote, text after quote]
  const cases: [string, string, string, string][] = [
    ['quote at the very start', '', 'Cytat na początku', ' i reszta.'],
    ['quote at the very end', 'Początek tekstu. ', 'cytat na końcu', ''],
    ['quote is the whole fragment', '', 'tylko cytat', ''],
    ['wide characters before', `${WIDE}${WIDE} wstęp ${WIDE} `, 'cytat po emoji', ' koniec'],
    ['combining sequences before', `${COMBINED} ${COMBINED}${COMBINED} `, 'cytat', ' koniec'],
    ['wide and combining inside the quote', 'Przed ', `a${WIDE}${COMBINED}b`, ' po'],
    ['quote starts on a combining mark', `x${COMBINED.slice(0, 1)}`, COMBINED.slice(1), ' po'],
  ];

  for (const [name, before, quote, after] of cases) {
    it(`wraps exactly the quote: ${name}`, async () => {
      const start = cp(before);
      const end = start + cp(quote);
      await load([fact('f.1', start, end, quote)]);
      await click('f.1');
      sourceRequests()[0].flush(fragment(before + quote + after, 0, [start, end]));
      http.expectOne((r) => r.url.endsWith('/clauses')).flush(clauses('f.1', 'a', 1));
      await settle();
      const marks = page().querySelectorAll('.source-fragment__text mark');
      expect(marks.length).toBe(1);
      expect(marks[0].textContent).toBe(quote);
      expect(page().querySelector('.source-fragment__text')?.textContent).toBe(
        before + quote + after,
      );
      expect(page().querySelector('.source-fragment__problem')).toBeNull();
    });
  }

  it('wraps the quote when the fragment starts after wide text on the whole source', async () => {
    const lead = `${WIDE}`.repeat(5) + 'abc'; // the API cut here, at code point 8
    const before = ' kontekst ';
    const quote = 'cytat';
    const fragStart = cp(lead);
    const start = fragStart + cp(before);
    const end = start + cp(quote);
    await load([fact('f.1', start, end, quote)]);
    await click('f.1');
    sourceRequests()[0].flush(fragment(before + quote + ' koniec', fragStart, [start, end]));
    http.expectOne((r) => r.url.endsWith('/clauses')).flush(clauses('f.1', 'a', 1));
    await settle();
    expect(page().querySelector('.source-fragment__text mark')?.textContent).toBe(quote);
    expect(page().querySelector('.source-fragment__problem')).toBeNull();
  });

  it('splitAtSpan leaves no lone surrogate on either side of a wide quote', () => {
    const text = `${WIDE}a${WIDE}`;
    const parts = splitAtSpan(text, 0, { char_start: 1, char_end: 3 });
    expect(parts).toEqual({ before: WIDE, marked: `a${WIDE}`, after: '' });
    expect(parts.before + parts.marked + parts.after).toBe(text);
  });
});

describe('a second click while the first is pending (race)', () => {
  it('shows the second fact only, even if the first answer is late', async () => {
    await load([fact('f.1', 0, 5, 'AAAAA'), fact('f.2', 0, 5, 'BBBBB')]);
    await click('f.1');
    const firstSources = sourceRequests();
    const firstClauses = http.match((r) => r.url === `${CASE_URL}/facts/f.1/clauses`);
    expect(firstSources.length).toBe(1);
    expect(firstClauses.length).toBe(1);

    await click('f.2');
    // Whatever the first request did, answer it now if it is still open.
    for (const req of firstSources) {
      if (!req.cancelled) req.flush(fragment('AAAAA reszta', 0, [0, 5]));
    }
    for (const req of firstClauses) {
      if (!req.cancelled) req.flush(clauses('f.1', 'PIERWSZY', 1));
    }
    await settle();
    // Now the second's answers.
    for (const req of sourceRequests()) req.flush(fragment('BBBBB reszta', 0, [0, 5]));
    http
      .match((r) => r.url === `${CASE_URL}/facts/f.2/clauses`)
      .forEach((req) => req.flush(clauses('f.2', 'DRUGI', 1)));
    await settle();

    expect(page().querySelector('.fact-statement')?.textContent).toContain('f.2');
    expect(page().querySelector('.source-fragment__text mark')?.textContent).toBe('BBBBB');
    expect(page().textContent).toContain('DRUGI');
    expect(page().textContent).not.toContain('PIERWSZY');
    expect(page().textContent).not.toContain('AAAAA');
  });

  it('shows the second fact when the second answers first and the first comes last', async () => {
    await load([fact('f.1', 0, 5, 'AAAAA'), fact('f.2', 0, 5, 'BBBBB')]);
    await click('f.1');
    const firstSources = sourceRequests();
    const firstClauses = http.match((r) => r.url === `${CASE_URL}/facts/f.1/clauses`);
    await click('f.2');
    for (const req of sourceRequests()) req.flush(fragment('BBBBB reszta', 0, [0, 5]));
    http
      .match((r) => r.url === `${CASE_URL}/facts/f.2/clauses`)
      .forEach((req) => req.flush(clauses('f.2', 'DRUGI', 1)));
    await settle();
    for (const req of firstSources) if (!req.cancelled) req.flush(fragment('AAAAA x', 0, [0, 5]));
    for (const req of firstClauses) if (!req.cancelled) req.flush(clauses('f.1', 'PIERWSZY', 1));
    await settle();
    expect(page().textContent).toContain('DRUGI');
    expect(page().textContent).not.toContain('PIERWSZY');
    expect(page().querySelector('.source-fragment__text mark')?.textContent).toBe('BBBBB');
    expect(page().querySelector('[role="alert"]')).toBeNull();
  });

  it('shows no error from the first request when the second replaces it', async () => {
    await load([fact('f.1', 0, 5, 'AAAAA'), fact('f.2', 0, 5, 'BBBBB')]);
    await click('f.1');
    const firstSources = sourceRequests();
    const firstClauses = http.match((r) => r.url === `${CASE_URL}/facts/f.1/clauses`);
    await click('f.2');
    for (const req of firstSources) {
      if (!req.cancelled) req.flush('x', { status: 500, statusText: 'Server Error' });
    }
    for (const req of firstClauses) {
      if (!req.cancelled) req.flush('x', { status: 500, statusText: 'Server Error' });
    }
    await settle();
    for (const req of sourceRequests()) req.flush(fragment('BBBBB reszta', 0, [0, 5]));
    http
      .match((r) => r.url === `${CASE_URL}/facts/f.2/clauses`)
      .forEach((req) => req.flush(clauses('f.2', 'DRUGI', 1)));
    await settle();
    expect(page().querySelector('[role="alert"]')).toBeNull();
  });
});

describe('the console', () => {
  it('receives no case text and no request body during a full session', async () => {
    const spies = (['log', 'info', 'warn', 'error', 'debug', 'trace'] as const).map((m) =>
      vi.spyOn(console, m).mockImplementation(() => undefined),
    );
    await load([fact('f.1', 0, cp(MARKER_TEXT), MARKER_TEXT)]);
    await click('f.1');
    sourceRequests()[0].flush(fragment(`${MARKER_TEXT} dalej`, 0, [0, cp(MARKER_TEXT)]));
    http.expectOne((r) => r.url.endsWith('/clauses')).flush(clauses('f.1', 'a', 1));
    await settle();
    // And a failing call, whose error object carries the response body.
    await click('f.1');
    const calls = spies.flatMap((s) => s.mock.calls.map((c) => JSON.stringify(c)));
    for (const text of calls) {
      expect(text).not.toContain(MARKER_TEXT);
    }
    expect(calls.length).toBe(0);
  });

  it('logs nothing, case text included, when a call fails', async () => {
    const spies = (['log', 'info', 'warn', 'error', 'debug'] as const).map((m) =>
      vi.spyOn(console, m).mockImplementation(() => undefined),
    );
    await load([fact('f.1', 0, 5, 'AAAAA')]);
    await click('f.1');
    sourceRequests()[0].flush({ detail: MARKER_TEXT }, { status: 500, statusText: 'Server Error' });
    http.expectOne((r) => r.url.endsWith('/clauses')).flush(clauses('f.1', 'a', 1));
    await settle();
    const calls = spies.flatMap((s) => s.mock.calls.map((c) => JSON.stringify(c)));
    expect(calls.join('')).not.toContain(MARKER_TEXT);
  });
});

describe('keyboard and roles', () => {
  it('lists every fact as a focusable native button that is not disabled', async () => {
    await load([fact('f.1', 0, 5, 'AAAAA'), fact('f.2', 0, 5, 'BBBBB')]);
    for (const id of ['f.1', 'f.2']) {
      const b = button(id);
      // A native button turns Enter and Space into a click; it must stay one.
      expect(b.tagName).toBe('BUTTON');
      expect(b.type).toBe('button');
      expect(b.disabled).toBe(false);
      expect(b.tabIndex).toBeGreaterThanOrEqual(0);
      b.focus();
      expect(document.activeElement).toBe(b);
    }
  });

  it('keeps the status and the alert regions out of each other', async () => {
    await load([fact('f.1', 0, 5, 'AAAAA')]);
    const status = page().querySelector('[role="status"]');
    expect(status).not.toBeNull();
    expect(status?.getAttribute('role')).toBe('status');
    expect(page().querySelector('[role="alert"]')).toBeNull();
  });

  it('shows a failed fragment request in an alert and the loading text goes away', async () => {
    await load([fact('f.1', 0, 5, 'AAAAA')]);
    await click('f.1');
    sourceRequests()[0].flush({ detail: 'nie ma' }, { status: 404, statusText: 'Not Found' });
    http.expectOne((r) => r.url.endsWith('/clauses')).flush(clauses('f.1', 'a', 1));
    await settle();
    expect(page().querySelector('[role="alert"]')?.textContent).toContain('HTTP 404');
    expect(page().querySelector('[role="status"]')?.textContent).not.toContain('Wczytywanie');
  });
});

describe('the top-k boundary', () => {
  async function open(rank: number | null, k: number): Promise<void> {
    await load([fact('f.1', 0, 5, 'AAAAA')]);
    await click('f.1');
    sourceRequests()[0].flush(fragment('AAAAA reszta', 0, [0, 5]));
    http.expectOne((r) => r.url.endsWith('/clauses')).flush(clauses('f.1', 'a', rank, k));
    await settle();
  }

  it('a gold clause at rank k is not missed', async () => {
    await open(3, 3);
    expect(page().querySelector('.clause-ranking__missed')).toBeNull();
  });

  it('a gold clause at rank k + 1 is missed', async () => {
    await open(4, 3);
    expect(page().querySelector('.clause-ranking__missed')?.textContent).toContain('poza top 3');
  });
});
