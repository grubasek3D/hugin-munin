/**
 * The key and the API count offsets in Unicode code points (Python's string indices); a
 * JavaScript string counts UTF-16 code units. They differ after any character outside the Basic
 * Multilingual Plane (one code point, two units). A combining mark is a code point of its own
 * on both sides, so it needs no conversion, and a span may start or end between a base letter
 * and its mark.
 */

import { Span } from './api-models';

/** The part of a fragment before the span, the span itself and the part after it. */
export interface SplitText {
  before: string;
  marked: string;
  after: string;
}

/** Length of `text` in code points. */
export function codePointLength(text: string): number {
  let n = 0;
  for (let i = 0; i < text.length; i += unitsAt(text, i)) {
    n++;
  }
  return n;
}

/** The UTF-16 index of code point `codePoint` of `text`; `codePointLength(text)` gives its end. */
export function utf16Index(text: string, codePoint: number): number {
  if (!Number.isInteger(codePoint) || codePoint < 0) {
    throw new RangeError(`not a code point offset: ${codePoint}`);
  }
  let index = 0;
  for (let n = 0; n < codePoint; n++) {
    if (index >= text.length) {
      throw new RangeError(`code point ${codePoint} lies past the text's end (${n})`);
    }
    index += unitsAt(text, index);
  }
  return index;
}

/**
 * Split a fragment at a span. `fragmentStart` is where the fragment begins in the whole text and
 * `span` lies on the whole text, both in code points; the span must lie inside the fragment.
 */
export function splitAtSpan(text: string, fragmentStart: number, span: Span): SplitText {
  const start = span.char_start - fragmentStart;
  const end = span.char_end - fragmentStart;
  if (start < 0 || end <= start) {
    throw new RangeError(
      `span ${span.char_start}-${span.char_end} does not lie in a fragment from ${fragmentStart}`,
    );
  }
  const from = utf16Index(text, start);
  const to = utf16Index(text, end);
  return { before: text.slice(0, from), marked: text.slice(from, to), after: text.slice(to) };
}

/** UTF-16 units of the code point at `index`: two for a surrogate pair, else one. */
function unitsAt(text: string, index: number): number {
  const unit = text.charCodeAt(index);
  if (unit >= 0xd800 && unit <= 0xdbff && index + 1 < text.length) {
    const next = text.charCodeAt(index + 1);
    if (next >= 0xdc00 && next <= 0xdfff) {
      return 2;
    }
  }
  return 1;
}
