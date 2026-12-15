import { expect, test as base } from '@playwright/test';

/**
 * What a test's browser context did, recorded from its start: every request it made, every
 * `securitypolicyviolation` event of its pages, and every console error and uncaught error.
 * The `watch` fixture checks after each test that every request stayed on the page's own
 * origin (127.0.0.1 and the API's port) and that nothing else was recorded.
 */
export interface PageWatch {
  readonly origin: string;
  readonly requests: string[];
  readonly violations: string[];
  readonly consoleErrors: string[];
  readonly pageErrors: string[];
}

/** The name of the binding the init script calls on a policy violation. */
const VIOLATION_BINDING = 'e2eReportViolation';

/**
 * The tests' `test`: every test gets the `watch` fixture, used or not. A request to another
 * origin is aborted before it leaves the browser, and recorded, so the test fails on it. In
 * the jail there is no network to leave to anyway (scripts/lib/e2e-in-jail.sh); this is the
 * page's own check.
 */
export const test = base.extend<{ watch: PageWatch }>({
  watch: [
    async ({ context, baseURL }, use) => {
      if (!baseURL) {
        throw new Error('no baseURL: run the tests with e2e/playwright.config.ts');
      }
      const watch: PageWatch = {
        origin: new URL(baseURL).origin,
        requests: [],
        violations: [],
        consoleErrors: [],
        pageErrors: [],
      };
      context.on('request', (request) => watch.requests.push(request.url()));
      context.on('console', (message) => {
        if (message.type() === 'error') {
          watch.consoleErrors.push(message.text());
        }
      });
      context.on('weberror', (error) => watch.pageErrors.push(error.error().message));
      await context.route(
        (url) => url.origin !== watch.origin,
        (route) => route.abort('blockedbyclient'),
      );
      // The listener runs before the page's own scripts. Playwright adds it through the
      // DevTools protocol, which the page's content security policy does not apply to, so the
      // policy itself stays as the API sends it.
      await context.exposeFunction(VIOLATION_BINDING, (violation: string) => {
        watch.violations.push(violation);
      });
      await context.addInitScript((binding: string) => {
        document.addEventListener('securitypolicyviolation', (event) => {
          const report = (window as unknown as Record<string, (text: string) => void>)[binding];
          report(
            `${event.effectiveDirective} blocked ${event.blockedURI || '(inline)'} ` +
              `at ${event.sourceFile || '(page)'}:${event.lineNumber}`,
          );
        });
      }, VIOLATION_BINDING);

      await use(watch);

      const elsewhere = watch.requests.filter((url) => new URL(url).origin !== watch.origin);
      expect.soft(elsewhere, `requests that left ${watch.origin}`).toEqual([]);
      expect.soft(watch.violations, 'securitypolicyviolation events').toEqual([]);
      expect.soft(watch.consoleErrors, 'console errors').toEqual([]);
      expect.soft(watch.pageErrors, 'uncaught errors in the page').toEqual([]);
    },
    { auto: true },
  ],
});

export { expect };
