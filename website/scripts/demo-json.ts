#!/usr/bin/env bun
/**
 * Generates public/demo.json with candding itself: `scores` are cosine similarities of the templated, normalized
 * query and passage vectors; `rerank_scores` are the cross-encoder's raw logits per pair, from `rerank --json`.
 */
import { spawnSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { DEMO_MODEL, DEMO_RERANK_MODEL, PASSAGES, QUERIES } from './demo-inputs';

const WORKSPACE = join(import.meta.dir, '..', '..');
const OUT = join(import.meta.dir, '..', 'public', 'demo.json');
const DEVICE = ['--device', 'cpu', '--dtype', 'f32'];

function cli(label: string, args: string[]): unknown {
  const result = spawnSync('cargo', ['run', '-q', '-p', 'candding-cli', '--', ...args, ...DEVICE, '--json'], {
    cwd: WORKSPACE,
    encoding: 'utf8',
  });
  if (result.status !== 0) {
    console.error(result.stderr);
    process.exit(1);
  }
  const stdout = result.stdout.trim();
  if (!stdout.startsWith('[')) {
    console.error(`unexpected cargo output for ${label}: stdout does not start with '['\n${result.stdout}`);
    process.exit(1);
  }
  return JSON.parse(stdout);
}

const embed = (texts: string[], flag: '--query' | '--passage') =>
  cli(`embed ${flag}`, ['embed', DEMO_MODEL, ...texts, flag]) as number[][];

// `rerank --json` prints `{ index, score }` best first; put the scores back in passage order.
function rerank(query: string): number[] {
  const ranked = cli(`rerank '${query}'`, ['rerank', DEMO_RERANK_MODEL, query, ...PASSAGES]) as { index: number; score: number }[];
  const row = new Array<number>(PASSAGES.length).fill(Number.NaN);
  for (const { index, score } of ranked) row[index] = Number(score.toFixed(4));
  if (row.some(Number.isNaN)) {
    console.error(`rerank '${query}' did not score every passage`);
    process.exit(1);
  }
  return row;
}

const dot = (a: number[], b: number[]) => a.reduce((sum, value, i) => sum + value * b[i], 0);

const queryVectors = embed(QUERIES, '--query');
const passageVectors = embed(PASSAGES, '--passage');
const scores = queryVectors.map((q) => passageVectors.map((p) => Number(dot(q, p).toFixed(4))));
const rerankScores = QUERIES.map(rerank);

const commitResult = spawnSync('git', ['rev-parse', 'HEAD'], { cwd: WORKSPACE, encoding: 'utf8' });
const commit = commitResult.stdout.trim();
if (commitResult.status !== 0 || !commit) {
  console.error('git rev-parse HEAD failed or printed no commit');
  process.exit(1);
}

const demo = {
  generated_from: { commit, model: DEMO_MODEL, rerank_model: DEMO_RERANK_MODEL, dtype: 'f32', device: 'cpu' },
  queries: QUERIES,
  passages: PASSAGES,
  scores,
  rerank_scores: rerankScores,
};
writeFileSync(OUT, `${JSON.stringify(demo, null, 2)}\n`);
console.log(`wrote public/demo.json (${QUERIES.length} queries × ${PASSAGES.length} passages, cosine and rerank)`);
