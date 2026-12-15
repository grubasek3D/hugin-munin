/**
 * The one Node global the e2e config reads. The frontend has no @types/node (a new package is a
 * networked step, rules/frontend.md), and Playwright's own types need nothing more for these
 * files. Remove this file if @types/node ever comes in: its `process` would clash with this one.
 */
declare const process: { readonly env: Readonly<Record<string, string | undefined>> };
