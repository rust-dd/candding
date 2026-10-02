#!/usr/bin/env bun
/**
 * Full docs audit, run by `just docs-check` and CI. Exit 1 on:
 *   1. frontmatter violations (delegates to lint-mdx.ts)
 *   2. an MDX page missing from its directory's meta.json, or a meta.json entry without a page
 *   3. a <RustExample path="…" /> that points at a missing file
 *   4. stale public/models.json or README table (delegates to models-json.ts --check)
 *   5. a registry family without content/docs/models/<family>.mdx
 *   6. a phase of any of the four catalogs without a roadmap table row for it carrying a verified badge
 *   7. "TODO", "TBD" or "coming soon" in any page
 */
import { spawnSync } from 'node:child_process';
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { parse } from 'yaml';
import { DEMO_MODEL, DEMO_RERANK_MODEL, PASSAGES, QUERIES } from './demo-inputs';

const SITE = join(import.meta.dir, '..');
const ROOT = join(SITE, 'content', 'docs');
const WORKSPACE = join(SITE, '..');
let errors = 0;

function fail(message: string) {
  errors += 1;
  console.error(`✘ ${message}`);
}

function* walk(dir: string): Generator<string> {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) yield* walk(full);
    else if (full.endsWith('.mdx')) yield full;
  }
}

function delegate(script: string, args: string[] = []) {
  const result = spawnSync('bun', ['run', script, ...args], { cwd: SITE, stdio: 'inherit' });
  if (result.error) {
    fail(`${script} failed to run: ${result.error.message}`);
    return;
  }
  if (result.status !== 0) errors += 1;
}

delegate('scripts/lint-mdx.ts');
delegate('scripts/models-json.ts', ['--check']);

function checkMeta(dir: string) {
  const entries = readdirSync(dir);
  const pages = entries.filter((e) => e.endsWith('.mdx') && e !== 'index.mdx').map((e) => e.replace(/\.mdx$/, ''));
  const folders = entries.filter((e) => statSync(join(dir, e)).isDirectory());
  const metaPath = join(dir, 'meta.json');
  let declared: string[] = [];
  if (pages.length > 0 || folders.length > 0) {
    try {
      declared = (JSON.parse(readFileSync(metaPath, 'utf8')).pages ?? []) as string[];
    } catch {
      fail(`${relative(WORKSPACE, dir)} has no valid meta.json`);
    }
  }
  const names = new Set(declared.filter((p) => !p.startsWith('---')));
  for (const page of [...pages, ...folders]) {
    if (!names.has(page)) fail(`${relative(WORKSPACE, join(dir, page))} is not listed in meta.json`);
  }
  for (const name of names) {
    if (name === 'index') continue;
    if (!existsSync(join(dir, `${name}.mdx`)) && !existsSync(join(dir, name))) fail(`${relative(WORKSPACE, metaPath)} lists ${name}, which does not exist`);
  }
  for (const folder of folders) checkMeta(join(dir, folder));
}
checkMeta(ROOT);

const rustExample = /<RustExample\s+path="([^"]+)"/g;
const banned = /\b(TODO|TBD|coming soon)\b/i;
for (const file of walk(ROOT)) {
  const src = readFileSync(file, 'utf8');
  for (const match of src.matchAll(rustExample)) {
    if (!existsSync(join(WORKSPACE, match[1]))) fail(`${relative(WORKSPACE, file)}: RustExample path ${match[1]} does not exist`);
  }
  const body = src.replace(/^---\n[\s\S]*?\n---/, '');
  if (banned.test(body)) fail(`${relative(WORKSPACE, file)} contains TODO, TBD or "coming soon"`);
}

const catalog = JSON.parse(readFileSync(join(SITE, 'public', 'models.json'), 'utf8')) as {
  models: { family: string; phase: number }[];
  sparse: { phase: number }[];
  multi_vector: { phase: number }[];
  rerank: { phase: number }[];
};
const families = new Set(catalog.models.map((m) => m.family));
for (const family of families) {
  const page = join(ROOT, 'models', `${family}.mdx`);
  if (!existsSync(page)) {
    fail(`registry family ${family} has no content/docs/models/${family}.mdx`);
    continue;
  }
  const fm = parse(readFileSync(page, 'utf8').match(/^---\n([\s\S]*?)\n---/)?.[1] ?? '') as { family?: string };
  if (fm.family !== family) fail(`content/docs/models/${family}.mdx must declare family: ${family}`);
}
const roadmapRows = readFileSync(join(ROOT, 'roadmap.mdx'), 'utf8').split('\n');
const phases = new Set(
  [...catalog.models, ...catalog.sparse, ...catalog.multi_vector, ...catalog.rerank].map((m) => m.phase),
);
// A phase with registered entries ships, so a planned row alone for it, as phase 5's second row is, does not count.
for (const phase of phases) {
  const shipped = roadmapRows.some(
    (row) => row.startsWith(`| ${phase} |`) && row.includes('<StatusBadge value="verified" />'),
  );
  if (!shipped) fail(`roadmap.mdx has no row for phase ${phase} carrying a verified badge`);
}

const demo = JSON.parse(readFileSync(join(SITE, 'public', 'demo.json'), 'utf8')) as {
  generated_from: { model: string; rerank_model?: string };
  queries: string[];
  passages: string[];
  scores: number[][];
  rerank_scores?: number[][];
};
const scoresEveryPair = (rows: number[][] | undefined) =>
  Array.isArray(rows) &&
  rows.length === QUERIES.length &&
  rows.every((row) => row.length === PASSAGES.length && row.every(Number.isFinite));
const demoConsistent =
  demo.generated_from.model === DEMO_MODEL &&
  demo.generated_from.rerank_model === DEMO_RERANK_MODEL &&
  JSON.stringify(demo.queries) === JSON.stringify(QUERIES) &&
  JSON.stringify(demo.passages) === JSON.stringify(PASSAGES) &&
  scoresEveryPair(demo.scores) &&
  scoresEveryPair(demo.rerank_scores);
if (!demoConsistent) fail('public/demo.json is stale; run just docs-demo');

if (errors > 0) {
  console.error(`\n${errors} error(s).`);
  process.exit(1);
}
console.log('✔ docs audit clean');
