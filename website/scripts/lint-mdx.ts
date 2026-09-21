#!/usr/bin/env bun
/**
 * Frontmatter check for every MDX file under content/docs/.
 * Hard-fails on schema violations, a missing category or status, and a description outside 20-160 characters.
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

let errors = 0;
for (const file of walk(ROOT)) {
  const rel = relative(WORKSPACE, file);
  const result = schema.safeParse(frontmatter(readFileSync(file, 'utf8')));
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
}

if (errors > 0) {
  console.error(`\n${errors} error(s).`);
  process.exit(1);
}
console.log('✔ MDX frontmatter OK');
