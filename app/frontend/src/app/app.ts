import { ChangeDetectionStrategy, Component, computed, inject, signal } from '@angular/core';
import { rxResource } from '@angular/core/rxjs-interop';
import { forkJoin, map, of, switchMap, throwError } from 'rxjs';

import { Citation, Fact, SearchOption, SourceSummary, SourceText } from './api-models';
import { ClauseRanking, searchLabel } from './clause-ranking/clause-ranking';
import { ApiError, ExplorerApi } from './explorer-api';
import { FactList } from './fact-list/fact-list';
import { SourceFragment } from './source-fragment/source-fragment';

/** The label the user asked for (scope brief, item 5): the facts are the key's. */
export const FACTS_FROM_KEY = 'fakty z klucza, nie z modelu';

/** A citation of the key and the fragment of its source the API sent for it. */
interface CitedFragment {
  citation: Citation;
  text: SourceText;
}

/** The case's origin in the page's language; an origin not listed here shows the API's label. */
const ORIGIN_LABELS: Readonly<Record<string, string>> = {
  synthetic: 'przypadek syntetyczny: wymyślony od początku do końca, bez prawdziwego pacjenta',
  open_source: 'przypadek z otwartego źródła',
};

/**
 * The case explorer's one view (step EX-UI): the key's facts; a click on one shows each cited
 * source fragment with the quote marked and, beside it, the top-k procedure clauses of the
 * stored retrieval run with the key's gold clause marked. There are no routes: the page is `/`
 * only, and the chosen fact lives in the page's state, not in its address. Styles: the global
 * stylesheet (see fact-list.ts).
 */
@Component({
  selector: 'app-root',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  imports: [ClauseRanking, FactList, SourceFragment],
  templateUrl: './app.html',
})
export class App {
  private readonly api = inject(ExplorerApi);

  protected readonly factsFromKey = FACTS_FROM_KEY;
  protected readonly searchLabel = searchLabel;

  /** The one case the API serves, with its key's facts and the stored run. */
  protected readonly overview = rxResource({
    stream: () =>
      this.api.cases().pipe(
        switchMap((cases) => {
          if (cases.length === 0) {
            return throwError(() => new ApiError(404, 'API: nie podaje żadnego przypadku'));
          }
          const caseId = cases[0].case_id;
          return forkJoin({
            detail: this.api.caseDetail(caseId),
            facts: this.api.facts(caseId),
            run: this.api.retrieval(caseId),
          });
        }),
      ),
  });

  protected readonly loaded = computed(() =>
    this.overview.hasValue() ? this.overview.value() : undefined,
  );

  private readonly selectedFactId = signal<string | null>(null);
  private readonly variantChoice = signal<string | null>(null);
  private readonly searchChoice = signal<string | null>(null);

  protected readonly selectedId = this.selectedFactId.asReadonly();

  protected readonly selectedFact = computed(() => {
    const id = this.selectedFactId();
    return this.loaded()?.facts.facts.find((fact) => fact.fact_id === id);
  });

  protected readonly originLabel = computed(() => {
    const detail = this.loaded()?.detail;
    return detail ? (ORIGIN_LABELS[detail.data_origin] ?? detail.data_origin_label) : '';
  });

  /** The Polish label when the API says the facts are the key's, else the API's own label. */
  protected readonly factsLabel = computed(() => {
    const facts = this.loaded()?.facts;
    return facts && facts.origin === 'key' ? FACTS_FROM_KEY : (facts?.facts_label ?? '');
  });

  protected readonly variant = computed(() => {
    const variants = this.loaded()?.run.variants ?? [];
    const chosen = this.variantChoice();
    return chosen !== null && variants.includes(chosen) ? chosen : (variants[0] ?? null);
  });

  protected readonly search = computed(() => {
    const searches = this.loaded()?.run.searches ?? [];
    const chosen = searches.find((option) => searchKey(option) === this.searchChoice());
    return chosen ?? searches.find((option) => option.search === 'exact') ?? searches[0] ?? null;
  });

  private readonly sources = computed(() => {
    const byId = new Map<string, SourceSummary>();
    for (const source of this.loaded()?.detail.sources ?? []) {
      byId.set(source.source_id, source);
    }
    return byId;
  });

  /** The cited fragments of the chosen fact, one per citation, in the key's order. */
  protected readonly fragments = rxResource({
    params: () => {
      const caseId = this.loaded()?.detail.case_id;
      const fact = this.selectedFact();
      return caseId && fact ? { caseId, fact } : undefined;
    },
    stream: ({ params }) =>
      params.fact.citations.length === 0
        ? of([])
        : forkJoin(
            params.fact.citations.map((citation) =>
              this.api
                .sourceText(
                  params.caseId,
                  citation.source_id,
                  citation.char_start,
                  citation.char_end,
                )
                .pipe(map((text): CitedFragment => ({ citation, text }))),
            ),
          ),
  });

  /** The chosen fact's top-k clauses in the chosen variant and search of the run. */
  protected readonly clauses = rxResource({
    params: () => {
      const loaded = this.loaded();
      const fact = this.selectedFact();
      const variant = this.variant();
      const search = this.search();
      if (!loaded || !fact || variant === null || search === null) {
        return undefined;
      }
      return {
        caseId: loaded.detail.case_id,
        factId: fact.fact_id,
        query: { variant, search: search.search, efSearch: search.ef_search, k: loaded.run.max_k },
      };
    },
    stream: ({ params }) => this.api.factClauses(params.caseId, params.factId, params.query),
  });

  protected readonly fragmentList = computed(() =>
    this.fragments.hasValue() ? this.fragments.value() : undefined,
  );
  protected readonly clauseList = computed(() =>
    this.clauses.hasValue() ? this.clauses.value() : undefined,
  );

  /** What the status line announces (role="status"). */
  protected readonly status = computed(() => {
    if (this.overview.isLoading()) {
      return 'Wczytywanie przypadku, faktów klucza i przebiegu wyszukiwania…';
    }
    const fact = this.selectedFact();
    if (fact && (this.fragments.isLoading() || this.clauses.isLoading())) {
      return `Wczytywanie fragmentów źródeł i klauzul dla faktu ${fact.fact_id}…`;
    }
    if (fact && this.fragmentList() && this.clauseList()) {
      return `Fakt ${fact.fact_id}: fragmenty źródeł i klauzule wczytane.`;
    }
    return '';
  });

  /** Every failed call, for the alert (role="alert"). */
  protected readonly errors = computed(() =>
    [this.overview.error(), this.fragments.error(), this.clauses.error()]
      .filter((error): error is Error => error !== undefined)
      .map((error) => error.message),
  );

  protected select(fact: Fact): void {
    this.selectedFactId.set(fact.fact_id);
  }

  protected chooseVariant(variant: string): void {
    this.variantChoice.set(variant);
  }

  protected chooseSearch(key: string): void {
    this.searchChoice.set(key);
  }

  protected searchKey(option: SearchOption): string {
    return searchKey(option);
  }

  protected source(sourceId: string): SourceSummary | undefined {
    return this.sources().get(sourceId);
  }
}

function searchKey(option: SearchOption): string {
  return option.ef_search === null ? option.search : `${option.search}:${option.ef_search}`;
}
