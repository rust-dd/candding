#!/usr/bin/env bun
/**
 * Frontmatter and prose check for every MDX file under content/docs/: the schema, a `since` no later than the
 * workspace version, and paragraphs that are not hard-wrapped.
 */
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join, relative } from 'node:path';
import { parse } from 'yaml';
import { z } from 'zod';

const ROOT = join(import.meta.dir, '..', 'content', 'docs');
const WORKSPACE = join(import.meta.dir, '..', '..');

const schema = z.object({
  title: z.string().min(1),
  description: z.string().min(20).max(160),
  category: z.enum(['concept', 'guide', 'family', 'reference', 'comparison', 'roadmap']),
  status: z.enum(['stable', 'experimental', 'planned']),
  since: z
    .string()
    .regex(/^\d+\.\d+(\.\d+)?(-[a-z0-9.]+)?$/)
    .optional(),
  family: z
    .enum([
      'bert',
      'qwen3',
      'gemma3',
      'xlm_roberta',
      'mpnet',
      'jina_bert',
      'nomic_bert',
      'modernbert',
      'gte_new',
      'xlm_roberta_flash',
    ])
    .optional(),
  phase: z.number().int().min(0).max(6).optional(),
  references: z
    .array(
      z.object({
        author: z.string(),
        year: z.number().int(),
        title: z.string(),
        arxiv: z.string().optional(),
        url: z.url().optional(),
      }),
    )
    .default([]),
});

export function* walk(dir: string): Generator<string> {
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) yield* walk(full);
    else if (full.endsWith('.mdx')) yield full;
  }
}

export function frontmatter(src: string): unknown {
  const match = src.match(/^---\n([\s\S]*?)\n---/);
  return match ? parse(match[1]) : {};
}

const triple = (version: string) => version.split(/[.-]/).slice(0, 3).map(Number);
const workspaceVersion = readFileSync(join(WORKSPACE, 'Cargo.toml'), 'utf8').match(
  /\[workspace\.package\][^[]*?\nversion = "([^"]+)"/,
)?.[1];
if (!workspaceVersion) throw new Error('no [workspace.package] version in Cargo.toml');

function laterThanWorkspace(since: string): boolean {
  const [a, b] = [triple(since), triple(workspaceVersion!)];
  const first = a.findIndex((part, i) => part !== b[i]);
  return first !== -1 && a[first] > b[first];
}

// A prose line is any non-blank line that is not a fence, heading, table row, list item, JSX, ESM or indented line.
const prose = (line: string) => line.trim() !== '' && !/^(\s|#|\||[-*+] |\d+\. |[<>/{]|```|import |export )/.test(line);

function hardWraps(src: string): number[] {
  const lines = src.split('\n');
  const bodyStart = src.startsWith('---\n') ? lines.indexOf('---', 1) + 1 : 0;
  const found: number[] = [];
  let fenced = false;
  let previousProse = false;
  for (let i = bodyStart; i < lines.length; i += 1) {
    if (lines[i].startsWith('```')) fenced = !fenced;
    const current = !fenced && prose(lines[i]);
    if (current && previousProse) found.push(i + 1);
    previousProse = current;
  }
  return found;
}

let errors = 0;
for (const file of walk(ROOT)) {
  const rel = relative(WORKSPACE, file);
  const src = readFileSync(file, 'utf8');
  const wraps = hardWraps(src);
  if (wraps.length > 0) {
    errors += 1;
    console.error(`✘ ${rel}: a paragraph continues on lines ${wraps.join(', ')}; write one paragraph per line`);
  }
  const result = schema.safeParse(frontmatter(src));
  if (!result.success) {
    errors += 1;
    console.error(`✘ ${rel}`);
    for (const issue of result.error.issues) console.error(`    ${issue.path.join('.')}: ${issue.message}`);
    continue;
  }
  if (result.data.category === 'family' && (!result.data.family || result.data.phase === undefined)) {
    errors += 1;
    console.error(`✘ ${rel}: family pages need \`family\` and \`phase\``);
  }
  if (result.data.since && laterThanWorkspace(result.data.since)) {
    errors += 1;
    console.error(`✘ ${rel}: since ${result.data.since} is later than the workspace version ${workspaceVersion}`);
  }
}

if (errors > 0) {
  console.error(`\n${errors} error(s).`);
  process.exit(1);
}
console.log('✔ MDX frontmatter and paragraphs OK');
