import type { Locator, Page } from '@playwright/test';

import type { Fact } from '../src/app/api-models';
import { findFact, readExplorer } from './explorer-data';
import { expect, test } from './fixtures';

/**
 * The explorer in a real browser (step PW1): the built page, served by the API with its content
 * security policy, driven in Playwright's headless Chromium. The DOM tests in jsdom
 * (src/app/*.spec.ts) check structure with the API mocked; these check the real page against
 * the real API: layout and styles, the keyboard, the policy, and every quote of the key. Every
 * test also passes the `watch` checks (fixtures.ts): no request off the page's origin, no
 * policy violation, no console error.
 */

/** The labels the user asked for (scope brief, item 5): where the data comes from. */
const SYNTHETIC_CASE = /^przypadek syntetyczny/;
const FACTS_FROM_KEY = 'fakty z klucza, nie z modelu';
const EXACT_SEARCH = 'dokładne (exact)';
const TRANSPARENT = 'rgba(0, 0, 0, 0)';

async function openExplorer(page: Page): Promise<void> {
  await page.goto('/');
  await expect(page.locator('.fact-list__fact').first()).toBeVisible();
}

function factButton(page: Page, fact: Fact): Locator {
  return page.locator(`.fact-list__fact[data-fact-id="${fact.fact_id}"]`);
}

/** Waits until the status line says the fact's fragments and clauses are in. */
async function expectLoaded(page: Page, fact: Fact): Promise<void> {
  await expect(page.getByRole('status')).toHaveText(
    `Fakt ${fact.fact_id}: fragmenty źródeł i klauzule wczytane.`,
  );
  await expect(page.getByRole('alert')).toHaveCount(0);
}

/**
 * One cited fragment per citation of the key, in the key's order, each with exactly one mark
 * whose text is the citation's quote, character for character (no whitespace folded).
 */
async function expectQuotesMarked(page: Page, fact: Fact): Promise<void> {
  const fragments = page.locator('app-source-fragment');
  await expect(fragments).toHaveCount(fact.citations.length);
  await expect(page.locator('mark')).toHaveCount(fact.citations.length);
  for (const [i, citation] of fact.citations.entries()) {
    const fragment = fragments.nth(i);
    await expect(fragment.locator('.source-fragment__id')).toHaveText(citation.source_id);
    const marks = fragment.locator('mark');
    await expect(marks).toHaveCount(1);
    expect(await marks.textContent(), `the mark of ${fact.fact_id}, citation ${i + 1}`).toBe(
      citation.quote,
    );
  }
}

test('the page names its data: a synthetic case, facts from the key, the stored run', async ({
  page,
  request,
}) => {
  const explorer = await readExplorer(request);
  expect(explorer.detail.data_origin).toBe('synthetic');
  await openExplorer(page);

  await expect(page.locator('.page-label--origin')).toHaveText(SYNTHETIC_CASE);
  await expect(page.locator('.page-label--facts')).toHaveText(FACTS_FROM_KEY);
  await expect(page.locator('.facts-label')).toHaveText(FACTS_FROM_KEY);
  await expect(page.locator('.page-label--run code')).toHaveText(explorer.run.run_id);
  await expect(page.locator('.page-case code')).toHaveText(explorer.detail.case_id);
  await expect(page.locator('.fact-list__fact')).toHaveCount(explorer.facts.length);
  await expect(page.locator('#variant-select')).toHaveValue(explorer.variant);
  await expect(page.locator('#search-select option:checked')).toHaveText(EXACT_SEARCH);
  // Before a click the panes say what a click shows.
  await expect(page.locator('.pane--source .hint')).toBeVisible();
  await expect(page.locator('.pane--clauses .hint')).toContainText(`top ${explorer.run.max_k}`);
});

test('a click on a fact shows its quote marked and the top k clauses with the gold one', async ({
  page,
  request,
}) => {
  const explorer = await readExplorer(request);
  const { fact, clauses } = await findFact(
    request,
    explorer,
    'cited once with a gold clause in the top k',
    (candidate, found) => candidate.citations.length === 1 && found.hits.some((hit) => hit.gold),
  );
  await openExplorer(page);
  await factButton(page, fact).click();
  await expectLoaded(page, fact);

  await expect(factButton(page, fact)).toHaveAttribute('aria-pressed', 'true');
  await expect(page.locator('.fact-statement code')).toHaveText(fact.fact_id);
  await expectQuotesMarked(page, fact);
  // The quote stands out: the mark is on screen, with a background of its own.
  const mark = page.locator('mark');
  await expect(mark).toBeVisible();
  const colours = await mark.evaluate((element) => ({
    mark: getComputedStyle(element).backgroundColor,
    text: getComputedStyle(element.parentElement ?? element).backgroundColor,
  }));
  expect(colours.mark).not.toBe(TRANSPARENT);
  expect(colours.mark).not.toBe(colours.text);

  // The clauses name the stored run and the variant they come from.
  await expect(page.locator('.clause-ranking__run')).toHaveText(explorer.run.run_id);
  await expect(page.locator('.clause-ranking__variant')).toHaveText(explorer.variant);
  await expect(page.locator('.clause-ranking__hit')).toHaveCount(clauses.hits.length);
  await expect(page.locator('.clause-ranking__rank')).toHaveText(
    clauses.hits.map((hit) => `#${hit.rank}`),
  );
  const goldHits = clauses.hits.filter((hit) => hit.gold);
  await expect(page.locator('.clause-ranking__hit--gold .clause-ranking__rank')).toHaveText(
    goldHits.map((hit) => `#${hit.rank}`),
  );
  const goldClauses = clauses.hits.flatMap((hit) =>
    hit.clauses.filter((clause) => clause.gold).map((clause) => clause.clause_id),
  );
  expect(goldClauses.every((id) => clauses.gold_clause_ids.includes(id))).toBe(true);
  await expect(page.locator('.clause--gold .clause__id')).toHaveText(goldClauses);
  await expect(page.locator('.clause-ranking__missed')).toHaveCount(0);
  // The gold hit is drawn apart from the others (a bar on its left edge).
  const gold = page.locator('.clause-ranking__hit--gold').first();
  await expect(gold).toBeVisible();
  expect(await gold.evaluate((element) => getComputedStyle(element).boxShadow)).not.toBe('none');
  const plain = page.locator('.clause-ranking__hit:not(.clause-ranking__hit--gold)');
  if ((await plain.count()) > 0) {
    expect(await plain.first().evaluate((element) => getComputedStyle(element).boxShadow)).toBe(
      'none',
    );
  }
  // No screenshot of a passing test (user decision 11 of 2026-12-12): it shows case text. A
  // failing one leaves Playwright's own screenshot and trace (playwright.config.ts); the
  // user's visual check goes through scripts/explorer-view.sh.
});

test('a fact is chosen with the keyboard: Tab to it, then Enter or Space', async ({
  page,
  request,
}) => {
  const explorer = await readExplorer(request);
  const [first, second] = explorer.facts;
  await openExplorer(page);

  // Nothing before the fact list takes focus.
  await page.keyboard.press('Tab');
  await expect(factButton(page, first)).toBeFocused();
  expect(
    await factButton(page, first).evaluate((element) => element.matches(':focus-visible')),
  ).toBe(true);
  await page.keyboard.press('Enter');
  await expectLoaded(page, first);
  await expect(factButton(page, first)).toHaveAttribute('aria-pressed', 'true');
  await expectQuotesMarked(page, first);

  await page.keyboard.press('Tab');
  await expect(factButton(page, second)).toBeFocused();
  await page.keyboard.press('Space');
  await expectLoaded(page, second);
  await expect(factButton(page, second)).toHaveAttribute('aria-pressed', 'true');
  await expect(factButton(page, first)).toHaveAttribute('aria-pressed', 'false');
  await expectQuotesMarked(page, second);
});

test('a fact whose gold clause is outside the top k shows it as missed', async ({
  page,
  request,
}) => {
  const explorer = await readExplorer(request);
  const { fact, clauses } = await findFact(
    request,
    explorer,
    'searched with its gold clause outside the top k',
    (_candidate, found) => found.searched && !found.hits.some((hit) => hit.gold),
  );
  await openExplorer(page);
  await factButton(page, fact).click();
  await expectLoaded(page, fact);

  await expect(page.locator('.clause-ranking__missed')).toBeVisible();
  await expect(page.locator('.clause-ranking__missed')).toContainText(
    `Złota klauzula poza top ${clauses.k}`,
  );
  await expect(page.locator('.clause-ranking__hit')).toHaveCount(clauses.hits.length);
  await expect(page.locator('.clause-ranking__hit--gold')).toHaveCount(0);
  await expect(page.locator('.clause--gold')).toHaveCount(0);
  if (clauses.gold_rank) {
    await expect(page.locator('.clause-ranking__clause-rank')).toHaveText(
      String(clauses.gold_rank.clause_rank ?? 'brak'),
    );
  }
});

test("every fact: each cited fragment has one mark, and its text is the key's quote", async ({
  page,
  request,
}) => {
  test.setTimeout(120_000);
  const explorer = await readExplorer(request);
  await openExplorer(page);
  for (const fact of explorer.facts) {
    await factButton(page, fact).click();
    await expectLoaded(page, fact);
    await expectQuotesMarked(page, fact);
  }
});

/** What the tests use of the Trusted Types API (not in TypeScript's DOM library). */
interface TrustedTypesWindow {
  trustedTypes: {
    createPolicy(
      name: string,
      rules: { createScript(text: string): string },
    ): {
      createScript(text: string): unknown;
    };
  };
}

test('the content security policy holds: own origin only, and a violation would be seen', async ({
  page,
  request,
  watch,
}) => {
  const explorer = await readExplorer(request);
  const response = await page.goto('/');
  const policy = response?.headers()['content-security-policy'] ?? '';
  for (const directive of [
    "default-src 'none'",
    "script-src 'self'",
    "style-src 'self'",
    "connect-src 'self'",
    "require-trusted-types-for 'script'",
  ]) {
    expect(policy).toContain(directive);
  }
  const fact = explorer.facts.find((candidate) => candidate.citations.length > 0);
  if (!fact) {
    throw new Error('no fact of the key has a citation');
  }
  await factButton(page, fact).click();
  await expectLoaded(page, fact);

  // The recorder saw the page's own requests, every one on its origin (the watch fixture checks
  // the origin again after the test).
  const paths = watch.requests.map((url) => new URL(url).pathname);
  expect(paths).toContain('/config.json');
  expect(paths.some((path) => /^\/main-[\w-]+\.js$/.test(path))).toBe(true);
  expect(paths.some((path) => /^\/styles-[\w-]+\.css$/.test(path))).toBe(true);
  expect(paths.some((path) => path.startsWith('/api/cases/'))).toBe(true);
  expect(watch.requests.filter((url) => new URL(url).origin !== watch.origin)).toEqual([]);
  expect(watch.violations).toEqual([]);

  // The listener works: an inline script, which the policy forbids, is reported and refused.
  // Its text comes from a Trusted Types policy of the test's own: a plain string would be
  // refused by Trusted Types first (the next test), and this one is about script-src.
  await page.evaluate(() => {
    const { trustedTypes } = window as unknown as TrustedTypesWindow;
    const rules = { createScript: (text: string) => text };
    const text = trustedTypes
      .createPolicy('e2e-inline', rules)
      .createScript('document.body.dataset["e2eInline"] = "ran";');
    const script = document.createElement('script');
    script.text = text as string;
    document.head.append(script);
  });
  await expect.poll(() => watch.violations.length).toBe(1);
  expect(watch.violations[0]).toContain('script-src');
  await expect(page.locator('body')).not.toHaveAttribute('data-e2e-inline', 'ran');
  await expect
    .poll(() => watch.consoleErrors.filter((text) => text.includes('Content Security Policy')))
    .toHaveLength(1);
  // That violation was the test's own: the page's record starts clean again.
  watch.violations.splice(0);
  watch.consoleErrors.splice(
    0,
    watch.consoleErrors.length,
    ...watch.consoleErrors.filter((text) => !text.includes('Content Security Policy')),
  );
});

test('Trusted Types are enforced: the page renders its facts, and a string into a sink is refused', async ({
  page,
  request,
  watch,
}) => {
  const explorer = await readExplorer(request);
  const response = await page.goto('/');
  expect(response?.headers()['content-security-policy'] ?? '').toContain(
    "require-trusted-types-for 'script'",
  );
  // The page runs under the policy unchanged (user decision D155, P45): the facts, a click,
  // the marked quotes, and no violation (the watch fixture checks it again after the test).
  await expect(page.locator('.fact-list__fact')).toHaveCount(explorer.facts.length);
  const fact = explorer.facts.find((candidate) => candidate.citations.length > 0);
  if (!fact) {
    throw new Error('no fact of the key has a citation');
  }
  await factButton(page, fact).click();
  await expectLoaded(page, fact);
  await expectQuotesMarked(page, fact);
  expect(watch.violations).toEqual([]);

  // A controlled call to an unsafe sink: markup from a plain string. Without Trusted Types it
  // would be written; with them it throws a TypeError, writes nothing and is reported.
  const outcome = await page.evaluate(() => {
    try {
      document.body.insertAdjacentHTML('beforeend', '<p id="e2e-sink">written</p>');
      return 'written';
    } catch (error) {
      return error instanceof TypeError ? 'refused' : `other: ${String(error)}`;
    }
  });
  expect(outcome).toBe('refused');
  await expect(page.locator('#e2e-sink')).toHaveCount(0);
  await expect.poll(() => watch.violations.length).toBe(1);
  expect(watch.violations[0]).toContain('require-trusted-types-for');
  await expect
    .poll(() => watch.consoleErrors.filter((text) => text.includes('TrustedHTML')))
    .toHaveLength(1);
  // That violation was the test's own: the page's record starts clean again.
  watch.violations.splice(0);
  watch.consoleErrors.splice(
    0,
    watch.consoleErrors.length,
    ...watch.consoleErrors.filter((text) => !text.includes('TrustedHTML')),
  );
});
