import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

import { FactClauses, SearchKind } from '../api-models';

/** A search of the run in words: the exact scan or HNSW with its `ef_search`. */
export function searchLabel(search: SearchKind, efSearch: number | null): string {
  return search === 'exact' ? 'dokładne (exact)' : `HNSW, ef_search ${efSearch ?? '?'}`;
}

/**
 * The top k ranked chunks of the stored run for one fact, their clauses, the key's gold marked.
 * The sheet has two ranks with two rules (hugin/retrieval/metrics.py, score_query), so each is
 * shown under its own label and rule, never as one bare "rank". A gold clause outside the top k
 * is shown as missed. Styles: clause-ranking.scss, imported by the global stylesheet (see
 * fact-list.ts).
 */
@Component({
  selector: 'app-clause-ranking',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './clause-ranking.html',
})
export class ClauseRanking {
  readonly clauses = input.required<FactClauses>();

  protected readonly clauseRule =
    'Pozycja pierwszej złotej klauzuli klucza wśród różnych klauzul, na które wskazują' +
    ' kolejne fragmenty rankingu.';
  protected readonly chunkRule =
    'Pozycja pierwszego fragmentu, który ściśle trafia złotą klauzulę: pokrywa co najmniej' +
    ' połowę krótszego z dwóch zakresów, fragmentu i klauzuli.';

  protected readonly search = computed(() =>
    searchLabel(this.clauses().search, this.clauses().ef_search),
  );

  /** The gold clause is not among the top k (or not found within the search's depth). */
  protected readonly missed = computed(() => {
    const clauses = this.clauses();
    const rank = clauses.gold_rank?.clause_rank ?? null;
    return clauses.searched && (rank === null || rank > clauses.k);
  });

  protected distance(value: number): string {
    return value.toFixed(4);
  }
}
