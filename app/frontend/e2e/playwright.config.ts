import { defineConfig } from '@playwright/test';

/**
 * The explorer's end-to-end tests (step PW1, user decision D112). Run them with
 * `scripts/e2e.sh RUN_ID` from the repository root: it builds the page and runs the API and
 * these tests in one unit of the app's network jail, where only loopback exists
 * (scripts/lib/e2e-in-jail.sh sets the two variables below). The files are named *.e2e.ts
 * and live outside src/, so `ng test`, which takes the spec files under src/, never runs them.
 *
 * Chromium is Playwright's headless shell from vendor/ms-playwright/ (PLAYWRIGHT_BROWSERS_PATH,
 * set by scripts/fe and the jail script); nothing is ever downloaded.
 */
const baseURL = process.env['E2E_BASE_URL'];
const runDir = process.env['E2E_RUN_DIR'];
if (!baseURL || !runDir) {
  throw new Error('E2E_BASE_URL and E2E_RUN_DIR are not set: run the tests with scripts/e2e.sh');
}

/**
 * Chromium's own calls home, off even though the jail leaves it no network: no background
 * networking (safe browsing lists, variations, promotions), no component updates, no crash
 * reports, no metrics upload, no domain reliability reports, no hyperlink-auditing pings. Every
 * host name but 127.0.0.1 resolves to nothing. Playwright passes some of these itself; they are
 * written out here so the intent stays visible.
 */
const NO_CALLS_HOME = [
  '--disable-background-networking',
  '--disable-component-update',
  '--disable-breakpad',
  '--disable-crash-reporter',
  '--metrics-recording-only',
  '--disable-domain-reliability',
  '--disable-client-side-phishing-detection',
  '--no-pings',
  '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1',
];

/**
 * What a run keeps (user decision 11 of 2026-12-12): a page with case text on it stays on disk
 * only for a failed test. A passing test's output directory is removed (`preserveOutput`), its
 * trace is dropped and no screenshot is taken; no test is filmed. results.json and the logs
 * hold names, statuses and times; a failure's message can quote the page.
 */
export default defineConfig({
  testDir: '.',
  testMatch: '*.e2e.ts',
  outputDir: `${runDir}/results`,
  preserveOutput: 'failures-only',
  forbidOnly: true,
  // A failure shows as one: no retry hides a flaky test.
  retries: 0,
  // One API process serves every test; the suite is small.
  workers: 1,
  reporter: [['list'], ['json', { outputFile: `${runDir}/results.json` }]],
  use: {
    baseURL,
    browserName: 'chromium',
    headless: true,
    locale: 'pl-PL',
    timezoneId: 'Europe/Warsaw',
    viewport: { width: 1440, height: 900 },
    // The page's content security policy stays in force: the tests check it.
    bypassCSP: false,
    serviceWorkers: 'block',
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'off',
    launchOptions: { args: NO_CALLS_HOME },
  },
});
