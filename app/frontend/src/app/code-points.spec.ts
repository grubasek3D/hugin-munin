import { codePointLength, splitAtSpan, utf16Index } from './code-points';

// U+1D538 (a letter outside the Basic Multilingual Plane): one code point, two UTF-16 units.
const WIDE = '\u{1D538}';
// "ból" with its "ó" decomposed: o + U+0301 COMBINING ACUTE ACCENT, four code points.
const DECOMPOSED = 'ból';

describe('code points', () => {
  it('counts a character outside the BMP once and a combining mark on its own', () => {
    expect(WIDE.length).toBe(2);
    expect(codePointLength(`a${WIDE}b`)).toBe(3);
    expect(codePointLength(DECOMPOSED)).toBe(4);
    expect(codePointLength('')).toBe(0);
  });

  it('maps a code point offset to the string index after a wide character', () => {
    const text = `a${WIDE}b`;
    expect(utf16Index(text, 0)).toBe(0);
    expect(utf16Index(text, 1)).toBe(1);
    expect(utf16Index(text, 2)).toBe(3);
    expect(utf16Index(text, 3)).toBe(4);
  });

  it('refuses an offset past the end or not a whole number', () => {
    expect(() => utf16Index(`a${WIDE}`, 3)).toThrow(RangeError);
    expect(() => utf16Index('abc', -1)).toThrow(RangeError);
    expect(() => utf16Index('abc', 1.5)).toThrow(RangeError);
  });

  it('splits at a span that follows and holds wide characters', () => {
    const before = `Wpis ${WIDE} z dyżuru: `;
    const quote = `${WIDE}${DECOMPOSED} o 14:20`;
    const after = `, potem ${WIDE} spokój.`;
    const start = [...before].length;
    const end = start + [...quote].length;
    // The span is in code points, as the API counts it; the string indices differ by 2 here.
    expect(start).toBe(before.length - 1);
    expect(splitAtSpan(before + quote + after, 0, { char_start: start, char_end: end })).toEqual({
      before,
      marked: quote,
      after,
    });
  });

  it('counts the span on the whole text when the fragment starts later', () => {
    const whole = `${WIDE}${WIDE}abc${DECOMPOSED}def`;
    const fragmentStart = 1; // the fragment drops the first wide character
    const fragment = [...whole].slice(fragmentStart).join('');
    const start = 5; // on the whole text: WIDE WIDE a b c | b o U+0301 l
    expect(
      splitAtSpan(fragment, fragmentStart, { char_start: start, char_end: start + 4 }),
    ).toEqual({ before: `${WIDE}abc`, marked: DECOMPOSED, after: 'def' });
  });

  it('keeps a combining mark with the letter only if the span does', () => {
    // The key's spans are code points: a span may end between "o" and its accent.
    expect(splitAtSpan(DECOMPOSED, 0, { char_start: 0, char_end: 2 })).toEqual({
      before: '',
      marked: 'bo',
      after: '́l',
    });
  });

  it('refuses a span outside the fragment or empty', () => {
    expect(() => splitAtSpan('abc', 5, { char_start: 4, char_end: 6 })).toThrow(RangeError);
    expect(() => splitAtSpan('abc', 0, { char_start: 2, char_end: 2 })).toThrow(RangeError);
    expect(() => splitAtSpan('abc', 0, { char_start: 1, char_end: 9 })).toThrow(RangeError);
  });
});
