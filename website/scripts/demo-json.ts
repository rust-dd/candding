#!/usr/bin/env bun
/**
 * Generates public/demo.json: the landing page's similarity demo, embedded by candding itself.
 * Queries go through the model's query template, passages through the passage template; scores are
 * dot products of the L2-normalized vectors, which is the cosine similarity the library reports.
 */
import { spawnSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { DEMO_MODEL, PASSAGES, QUERIES } from './demo-inputs';

const WORKSPACE = join(import.meta.dir, '..', '..');
const OUT = join(import.meta.dir, '..', 'public', 'demo.json');

function embed(texts: string[], flag: '--query' | '--passage'): number[][] {
  const args = ['run', '-q', '-p', 'candding-cli', '--', 'embed', DEMO_MODEL, ...texts, flag, '--device', 'cpu', '--json'];
  const result = spawnSync('cargo', args, { cwd: WORKSPACE, encoding: 'utf8' });
  if (result.status !== 0) {
    console.error(result.stderr);
    process.exit(1);
  }
  const stdout = result.stdout.trim();
  if (!stdout.startsWith('[')) {
    console.error(`unexpected cargo output for '${flag}': stdout does not start with '['\n${result.stdout}`);
    process.exit(1);
  }
  return JSON.parse(stdout) as number[][];
}

const dot = (a: number[], b: number[]) => a.reduce((sum, value, i) => sum + value * b[i], 0);

const queryVectors = embed(QUERIES, '--query');
const passageVectors = embed(PASSAGES, '--passage');
const scores = queryVectors.map((q) => passageVectors.map((p) => Number(dot(q, p).toFixed(4))));

const commitResult = spawnSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: WORKSPACE, encoding: 'utf8' });
const commit = commitResult.stdout.trim();
if (commitResult.status !== 0 || !commit) {
  console.error('git rev-parse --short HEAD failed or printed no commit');
  process.exit(1);
}

const demo = {
  generated_from: { commit, model: DEMO_MODEL, dtype: 'f32', device: 'cpu' },
  queries: QUERIES,
  passages: PASSAGES,
  scores,
};
writeFileSync(OUT, `${JSON.stringify(demo, null, 2)}\n`);
console.log(`wrote public/demo.json (${QUERIES.length} queries × ${PASSAGES.length} passages)`);
