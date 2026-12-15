// The checks of scripts/fetch-playwright.sh on npm's own data (user decision D114,
// 2026-11-14): the registry's metadata of the pinned package before anything is fetched,
// package-lock.json after npm wrote it and before any package is downloaded, and the
// installed packages after npm ci. It reads files only, no network. Run it with Node 26 from
// /opt/node: it loads npm's own semver from the npm beside that node.
//
//   node npm-lock-check.cjs meta VIEW_JSON NAME VERSION
//   node npm-lock-check.cjs lock REGISTRY BEFORE_LOCK AFTER_LOCK PACKAGE_JSON NAME VERSION
//   node npm-lock-check.cjs installed BEFORE_LOCK AFTER_LOCK FRONTEND_DIR
//
// meta: VIEW_JSON is the output of `npm view NAME@VERSION --json`. Refused: an empty output
// (the version is not on the registry), another name or version, a deprecated release, an
// engines.node range that does not accept this Node. Printed: the release's date and age
// (with a note under 14 days, never a refusal), engines, integrity and dependencies, and the
// registry's `latest` with its date.
//
// lock: BEFORE_LOCK is package-lock.json before npm added the package, AFTER_LOCK after it.
// Refused, in the whole new lock: a package name that looks like telemetry, an entry without
// a sha512 integrity hash (a bundled or linked one included), an entry resolved from anywhere
// but REGISTRY; an entry of the old lock removed or changed; a new entry whose engines.node
// does not accept this Node; NAME not at exactly VERSION in package.json's devDependencies,
// in the lock's root and in its own entry. Printed: one line per new entry.
//
// installed: every new entry that npm ci installed into FRONTEND_DIR has the lock's name and
// version and an engines.node that accepts this Node; a new entry not installed must be an
// optional one. Printed: one line per new entry.
//
// Exit status: 0 when nothing is refused, 1 with one line per reason on stderr, 64 on a usage
// error.
'use strict';

const fs = require('node:fs');
const path = require('node:path');

const semver = require(
  path.join(
    path.dirname(fs.realpathSync(process.execPath)),
    '..',
    'lib',
    'node_modules',
    'npm',
    'node_modules',
    'semver',
  ),
);

// Words of telemetry, tracing, error-reporting and analytics SDKs in npm package names.
// .ai/rules/data-handling.md names sentry, posthog, opentelemetry and datadog; the rest are
// the families of tests/test_no_telemetry.py and scripts/fetch-explorer-deps.sh with their npm
// names, and their kin on npm. A word matches between the separators of a name (@ / . _ -):
// @sentry/node, dd-trace, posthog-js and @microsoft/applicationinsights-web match;
// "insights" or "segments" inside a longer word do not.
const TELEMETRY_WORDS = [
  'opentelemetry',
  'otel',
  'telemetry',
  'sentry',
  'raven',
  'posthog',
  'datadog',
  'dd-trace',
  'ddtrace',
  'newrelic',
  'elastic-apm',
  'honeycombio',
  'rollbar',
  'bugsnag',
  'raygun',
  'logrocket',
  'logfire',
  'langsmith',
  'langfuse',
  'helicone',
  'traceloop',
  'openllmetry',
  'arizeai',
  'applicationinsights',
  '1ds',
  'analytics',
  'segment',
  'amplitude',
  'mixpanel',
  'insight',
  'faro',
  'statsig',
  'launchdarkly',
  'countly',
  'matomo',
  'plausible',
  'snowplow',
  'rudderstack',
  'keen',
];
const TELEMETRY_RE = new RegExp(
  `(?:^|[@/._-])(?:${TELEMETRY_WORDS.map((w) => w.replace(/[.-]/g, '\\$&')).join('|')})(?=$|[/._-])`,
  'i',
);
const MIN_AGE_DAYS = 14;

const problems = [];
const refuse = (line) => problems.push(line);

function readJson(file) {
  return JSON.parse(fs.readFileSync(file, 'utf8'));
}

function readLock(file) {
  const lock = readJson(file);
  if (!lock.packages || typeof lock.packages !== 'object' || !lock.packages['']) {
    throw new Error(`${file}: no "packages" map with a root entry (lockfileVersion 2 or 3)`);
  }
  return lock;
}

// [key, entry] for every package of a lock, the root ("") left out.
function entries(lock) {
  return Object.entries(lock.packages).filter(([key]) => key !== '');
}

// The folder's package name, from the lock key node_modules/a/node_modules/@s/b -> @s/b.
function folderName(key) {
  const at = key.lastIndexOf('node_modules/');
  return at < 0 ? key : key.slice(at + 'node_modules/'.length);
}

function acceptsThisNode(engines) {
  const range = engines && engines.node;
  return !range || semver.satisfies(process.version, range);
}

function describe(key, entry) {
  const flags = [];
  if (entry.optional) flags.push('optional');
  if (entry.os) flags.push(`os ${[].concat(entry.os).join(',')}`);
  if (entry.cpu) flags.push(`cpu ${[].concat(entry.cpu).join(',')}`);
  if (entry.hasInstallScript) flags.push('has an install script, not run');
  const shown = key.replace(/^node_modules\//, '');
  return `${shown}@${entry.version} ${entry.integrity} ${entry.resolved}${
    flags.length ? ` (${flags.join('; ')})` : ''
  }`;
}

function added(before, after) {
  return entries(after).filter(([key]) => !Object.hasOwn(before.packages, key));
}

function meta(viewFile, name, version) {
  const text = fs.readFileSync(viewFile, 'utf8').trim();
  if (!text) {
    refuse(`${name}@${version} is not on the registry (npm view printed nothing)`);
    return;
  }
  const view = JSON.parse(text);
  if (Array.isArray(view) || view.name !== name || view.version !== version) {
    refuse(`npm view answered for ${view.name}@${view.version}, not ${name}@${version}`);
    return;
  }
  const time = view.time || {};
  const published = time[version];
  const days = published ? Math.floor((Date.now() - Date.parse(published)) / 86400000) : NaN;
  const engines = (view.engines && view.engines.node) || '(none)';
  const when = published ? `published ${published} (${days} days ago)` : 'publish time unknown';
  console.log(`${name}@${version}: ${when}`);
  console.log(`  engines.node: ${engines}; this Node: ${process.version}`);
  console.log(`  integrity: ${view.dist && view.dist.integrity}`);
  const deps = { ...view.dependencies, ...view.optionalDependencies };
  console.log(
    `  dependencies: ${Object.entries(deps)
      .map(([n, v]) => `${n}@${v}`)
      .join(', ') || '(none)'}`,
  );
  const latest = view['dist-tags'] && view['dist-tags'].latest;
  console.log(`  registry's latest: ${latest}, published ${time[latest]}`);
  // The age is for the review, not a gate: D98 took the newest release over a waiting period.
  if (published && days < MIN_AGE_DAYS) {
    console.log(`  note: younger than ${MIN_AGE_DAYS} days (D98: the monitor reviews the lock)`);
  }
  if (view.deprecated) refuse(`${name}@${version} is deprecated: ${view.deprecated}`);
  if (!acceptsThisNode(view.engines)) {
    refuse(`${name}@${version}: engines.node "${engines}" does not accept ${process.version}`);
  }
}

function lock(registry, beforeFile, afterFile, packageFile, name, version) {
  const before = readLock(beforeFile);
  const after = readLock(afterFile);
  const pkg = readJson(packageFile);
  const devDep = (pkg.devDependencies || {})[name];
  if (devDep !== version) {
    refuse(`package.json: devDependencies["${name}"] is ${JSON.stringify(devDep)}, not "${version}"`);
  }
  const rootDep = (after.packages[''].devDependencies || {})[name];
  if (rootDep !== version) {
    refuse(`lock root: devDependencies["${name}"] is ${JSON.stringify(rootDep)}, not "${version}"`);
  }
  const own = after.packages[`node_modules/${name}`];
  if (!own || own.version !== version) {
    refuse(`lock: node_modules/${name} is ${own ? own.version : 'missing'}, not ${version}`);
  }
  for (const [key, entry] of entries(after)) {
    for (const n of new Set([folderName(key), entry.name].filter(Boolean))) {
      if (TELEMETRY_RE.test(n)) refuse(`${key}: "${n}" looks like a telemetry package`);
    }
    if (entry.link) refuse(`${key}: a link to ${entry.resolved}, not a package from the registry`);
    else if (entry.inBundle) refuse(`${key}: bundled in its parent, no integrity hash of its own`);
    else {
      if (!/^sha512-[A-Za-z0-9+/]+={0,2}$/.test(entry.integrity || '')) {
        refuse(`${key}: no sha512 integrity hash (${JSON.stringify(entry.integrity)})`);
      }
      if (typeof entry.resolved !== 'string' || !entry.resolved.startsWith(registry)) {
        refuse(`${key}: resolved from ${JSON.stringify(entry.resolved)}, not ${registry}`);
      }
    }
  }
  for (const [key, old] of entries(before)) {
    const now = after.packages[key];
    if (!now) refuse(`${key}: removed from the lock`);
    else if (
      now.version !== old.version ||
      now.integrity !== old.integrity ||
      now.resolved !== old.resolved
    ) {
      refuse(`${key}: changed from ${old.version} to ${now.version}`);
    }
  }
  const fresh = added(before, after);
  for (const [key, entry] of fresh) {
    if (!acceptsThisNode(entry.engines)) {
      refuse(`${key}: engines.node "${entry.engines.node}" does not accept ${process.version}`);
    }
    console.log(describe(key, entry));
  }
  if (!fresh.length) refuse('the lock has no new entry');
}

function installed(beforeFile, afterFile, frontendDir) {
  const before = readLock(beforeFile);
  const after = readLock(afterFile);
  for (const [key, entry] of added(before, after)) {
    const file = path.join(frontendDir, key, 'package.json');
    if (!fs.existsSync(file)) {
      if (entry.optional) console.log(`not installed (optional on this platform): ${key}`);
      else refuse(`${key}: in the lock but not installed`);
      continue;
    }
    const pkg = readJson(file);
    const name = entry.name || folderName(key);
    if (pkg.name !== name || pkg.version !== entry.version) {
      refuse(`${key}: installed ${pkg.name}@${pkg.version}, the lock says ${name}@${entry.version}`);
    }
    if (!acceptsThisNode(pkg.engines)) {
      refuse(`${key}: engines.node "${pkg.engines.node}" does not accept ${process.version}`);
    }
    console.log(`installed: ${key} ${pkg.version} (engines.node ${(pkg.engines || {}).node || '(none)'})`);
  }
}

const COMMANDS = { meta: [meta, 3], lock: [lock, 6], installed: [installed, 3] };
const [command, ...args] = process.argv.slice(2);
if (!Object.hasOwn(COMMANDS, command) || args.length !== COMMANDS[command][1]) {
  console.error('usage: npm-lock-check.cjs meta|lock|installed ARGS... (see the header)');
  process.exit(64);
}
try {
  COMMANDS[command][0](...args);
} catch (error) {
  refuse(`${command}: ${error.message}`);
}
if (problems.length) {
  for (const line of problems) console.error(`refused: ${line}`);
  process.exit(1);
}
