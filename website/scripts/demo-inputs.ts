#!/usr/bin/env bun
/**
 * The landing similarity demo's fixed inputs, shared by the generator (`demo-json.ts`)
 * and the audit's staleness check (`docs-audit.ts`).
 */

export const DEMO_MODEL = 'BAAI/bge-small-en-v1.5';

export const DEMO_RERANK_MODEL = 'cross-encoder/ms-marco-MiniLM-L6-v2';

export const QUERIES = [
  'how do I share a map between threads',
  'what does an embedding model do',
  'why is my benchmark so slow',
  'how are similarity scores computed',
  'does this run on a mac gpu',
];

export const PASSAGES = [
  'Wrap the HashMap in a Mutex, or use DashMap when many threads write at once.',
  'Embeddings turn text into vectors so that similar meanings land close together.',
  'Cosine similarity is the dot product of two vectors after each is scaled to unit length.',
  'Measure throughput from a release build; a debug build leaves your own crate unoptimized.',
  'Mean pooling averages the token states, weighted by the attention mask so padding is ignored.',
  'Apple Metal runs the same forward pass as the CPU; only the attention kernel differs.',
];
