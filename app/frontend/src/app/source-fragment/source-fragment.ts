import { ChangeDetectionStrategy, Component, computed, input } from '@angular/core';

import { SourceSummary, SourceText } from '../api-models';
import { SplitText, splitAtSpan } from '../code-points';

interface Highlighted {
  parts?: SplitText;
  problem?: string;
}

/**
 * One cited fragment of a source with the quote marked. The API counts the span in code points
 * on the whole rendered text; code-points.ts turns it into string indices of the fragment. The
 * marked text is checked against the key's quote, and a mismatch is shown, not hidden. Styles:
 * source-fragment.scss, imported by the global stylesheet (see fact-list.ts).
 */
@Component({
  selector: 'app-source-fragment',
  standalone: true,
  changeDetection: ChangeDetectionStrategy.OnPush,
  templateUrl: './source-fragment.html',
})
export class SourceFragment {
  readonly fragment = input.required<SourceText>();
  /** The quote of the key's citation (the API's text at the span). */
  readonly quote = input.required<string>();
  readonly source = input<SourceSummary | undefined>(undefined);

  protected readonly title = computed(() => {
    const source = this.source();
    return source ? (source.title_as_written ?? source.doc_type_label ?? source.doc_type) : null;
  });

  protected readonly highlighted = computed<Highlighted>(() => {
    const fragment = this.fragment();
    if (fragment.highlight === null) {
      return { problem: 'API nie zaznaczyło zakresu cytatu.' };
    }
    let parts: SplitText;
    try {
      parts = splitAtSpan(fragment.text, fragment.fragment_start, fragment.highlight);
    } catch (error: unknown) {
      const reason = error instanceof Error ? error.message : String(error);
      return { problem: `Zakresu cytatu nie da się zaznaczyć: ${reason}` };
    }
    if (parts.marked !== this.quote()) {
      return { parts, problem: 'Zaznaczony tekst różni się od cytatu klucza.' };
    }
    return { parts };
  });
}
