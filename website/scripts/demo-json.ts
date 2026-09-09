#!/usr/bin/env bun
/**
 * Generates public/demo.json: the landing page's similarity demo, embedded by candding itself.
 * Queries go through the model's query template, passages through the passage template; scores are
 * dot products of the L2-normalized vectors, which is the cosine similarity the library reports.
 */
import { spawnSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';

const WORKSPACE = join(import.meta.dir, '..', '..');
const OUT = join(import.meta.dir, '..', 'public', 'demo.json');
const MODEL = 'BAAI/bge-small-en-v1.5';

const QUERIES = [
  'how do I share a map between threads',
  'what does an embedding model do',
  'why is my benchmark so slow',
  'how are similarity scores computed',
  'does this run on a mac gpu',
];

const PASSAGES = [
  'Wrap the HashMap in a Mutex, or use DashMap when many threads write at once.',
  'Embeddings turn text into vectors so that similar meanings land close together.',
  'Cosine similarity is the dot product of two vectors after each is scaled to unit length.',
  'Measure throughput from a release build; debug builds compile dependencies without optimizations.',
  'Mean pooling averages the token states, weighted by the attention mask so padding is ignored.',
  'Apple Metal runs the same forward pass as the CPU; only the attention kernel differs.',
];

function embed(texts: string[], flag: '--query' | '--passage'): number[][] {
  const args = ['run', '-q', '-p', 'candding-cli', '--', 'embed', MODEL, ...texts, flag, '--device', 'cpu', '--json'];
  const result = spawnSync('cargo', args, { cwd: WORKSPACE, encoding: 'utf8' });
  if (result.status !== 0) {
    console.error(result.stderr);
    process.exit(1);
  }
  return JSON.parse(result.stdout.slice(result.stdout.indexOf('['))) as number[][];
}

const dot = (a: number[], b: number[]) => a.reduce((sum, value, i) => sum + value * b[i], 0);

const queryVectors = embed(QUERIES, '--query');
const passageVectors = embed(PASSAGES, '--passage');
const scores = queryVectors.map((q) => passageVectors.map((p) => Number(dot(q, p).toFixed(4))));
const commit = spawnSync('git', ['rev-parse', '--short', 'HEAD'], { cwd: WORKSPACE, encoding: 'utf8' }).stdout.trim();

const demo = {
  generated_from: { commit, model: MODEL, dtype: 'f32', device: 'cpu' },
  queries: QUERIES,
  passages: PASSAGES,
  scores,
};
writeFileSync(OUT, `${JSON.stringify(demo, null, 2)}\n`);
console.log(`wrote public/demo.json (${QUERIES.length} queries × ${PASSAGES.length} passages)`);
