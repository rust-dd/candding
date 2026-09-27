#!/usr/bin/env bun
/**
 * Generates public/models.json from the registry, and updates the README model table
 * between <!-- models:start --> and <!-- models:end --> when the README has one.
 * `--check` exits 1 when models.json is stale, when a present README table is stale, or
 * when the README has exactly one of the two markers.
 */
import { spawnSync } from 'node:child_process';
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const WORKSPACE = join(import.meta.dir, '..', '..');
const JSON_PATH = join(import.meta.dir, '..', 'public', 'models.json');
const README_PATH = join(WORKSPACE, 'README.md');
const START = '<!-- models:start -->';
const END = '<!-- models:end -->';
const FAMILY_NAMES: Record<string, string> = {
  bert: 'BERT',
  qwen3: 'Qwen3',
  gemma3: 'Gemma3',
  xlm_roberta: 'XLM-RoBERTa',
  mpnet: 'MPNet',
  jina_bert: 'JinaBERT',
  nomic_bert: 'NomicBERT',
  modernbert: 'ModernBERT',
  gte_new: 'GTE (new)',
};

interface Backends {
  cpu: string;
  metal: string;
  cuda: string;
}

interface Dtypes {
  f32: string;
  f16: string;
  bf16: string;
}

/** `Backends`' own cpu/metal/cuda triple, once per numeric format instead of once per model, mirroring
 * `registry::DtypeBackendSupport`: every descriptor below carries it, because a dtype's support can differ by
 * device. */
interface DtypeBackends {
  f32: Backends;
  f16: Backends;
  bf16: Backends;
}

interface Descriptor {
  id: string;
  family: string;
  dim: number;
  default_max_length: number;
  pooling: string;
  normalize: boolean;
  license: string;
  size_gb: number;
  phase: number;
  mrl: boolean;
  layer_norm_after_pooling: boolean;
  backends: Backends;
  default_dtype: string;
  dtype_backends: DtypeBackends;
}

/**
 * Mirrors `registry::sparse::SparseDescriptor`'s own JSON shape: no `dim`, `pooling` or `normalize`, since a
 * sparse row's width is `vocab_size` and its head decides what pooled and normalized mean. `family` is `null`
 * for `Qdrant/bm25`'s own `computed` entry, which has no encoder to name one for; `head_source`/`head_revision`
 * are present only on `Qdrant/minicoil-v1`'s own entry, the one sparse row whose extra files live in a second
 * repository.
 */
interface SparseDescriptor {
  id: string;
  family: string | null;
  head: string;
  vocab_size: number;
  default_max_length: number;
  backends: Backends;
  dtype_backends: DtypeBackends;
  license: string;
  size_gb: number;
  phase: number;
  weights: string;
  gated: boolean;
  head_source?: string;
  head_revision?: string;
  computation: string;
}

/**
 * Mirrors `registry::multi_vector::MultiVectorDescriptor`'s own JSON shape: no `dim`, `pooling` or `normalize`
 * in the dense sense and no `vocab_size`, since a multi-vector row's width is `projection_out` and its head
 * decides what pooled means. `query_marker`/`document_marker`/`query_length` are `null` for `BAAI/bge-m3`,
 * whose own head marks no such contract, not merely unset.
 */
interface MultiVectorDescriptor {
  id: string;
  family: string;
  head: string;
  default_max_length: number;
  keeps_cls_row: boolean;
  projection_in: number;
  projection_out: number;
  projection_bias: boolean;
  normalize: boolean;
  score_reduction: string;
  query_marker: string | null;
  document_marker: string | null;
  query_length: number | null;
  position_scheme: string | null;
  backends: Backends;
  dtype_backends: DtypeBackends;
  license: string;
  size_gb: number;
  phase: number;
  weights: string;
  gated: boolean;
}

/**
 * Mirrors `registry::rerank::RerankDescriptor`'s own JSON shape: a rerank row scores a (query, document) pair, so
 * it has no `dim`, `vocab_size` or `projection_out`. `alibi_variant` is `null` for every entry that stores none, and
 * `position_scheme` for every family but the flash one.
 */
interface RerankDescriptor {
  id: string;
  family: string;
  head: { kind: string; [detail: string]: string | number };
  default_max_length: number;
  score_activation: string;
  input: { kind: string; [detail: string]: string | number };
  alibi_variant: string | null;
  position_scheme: string | null;
  default_dtype: string;
  backends: Backends;
  dtype_backends: DtypeBackends;
  license: string;
  size_gb: number;
  phase: number;
  weights: string;
  gated: boolean;
}

function run(cmd: string, args: string[]): string {
  const result = spawnSync(cmd, args, { cwd: WORKSPACE, encoding: 'utf8' });
  if (result.status !== 0) {
    console.error(result.stderr);
    process.exit(1);
  }
  return result.stdout;
}

function cell(support: string): string {
  return support === 'verified' ? '✓' : support;
}

const DTYPE_KEYS: (keyof Dtypes)[] = ['f32', 'f16', 'bf16'];
const GLYPHS: Record<string, string> = { verified: '✓', untested: '?', unsupported: '✗', pending: '…' };

/** All three dtypes with a status glyph, the default first and bold, its verified siblings next. Reads each
 * dtype's own `metal` cell rather than a flat status: every dense entry's model-wide Metal status is `verified`,
 * so this cell always carries exactly the registry's flat per-dtype status, keeping this table's own rendering
 * unchanged while `dtype_backends` itself carries the fuller per-device story for the site's own table
 * (`ModelTableClient.tsx`) to show. */
function dtypesCell(m: Descriptor): string {
  const defaultKey = m.default_dtype as keyof Dtypes;
  const rest = DTYPE_KEYS.filter((k) => k !== defaultKey);
  const status = (k: keyof Dtypes) => m.dtype_backends[k].metal;
  const ordered: (keyof Dtypes)[] = [
    defaultKey,
    ...rest.filter((k) => status(k) === 'verified'),
    ...rest.filter((k) => status(k) !== 'verified'),
  ];
  return ordered.map((k) => `${k === defaultKey ? `**${k}**` : k}${GLYPHS[status(k)] ?? ''}`).join(' ');
}

function table(models: Descriptor[]): string {
  const rows = models.map(
    (m) =>
      `| ${m.id} | ${FAMILY_NAMES[m.family] ?? m.family} | ${m.dim} | ${m.pooling} | ${m.default_max_length} | ${dtypesCell(m)} | ${cell(m.backends.cpu)} | ${cell(m.backends.metal)} | ${cell(m.backends.cuda)} | ${m.license} |`,
  );
  return [
    '| Model | Family | Dim | Pooling | Max length | Dtypes | CPU | Metal | CUDA | License |',
    '|---|---|---|---|---|---|---|---|---|---|',
    ...rows,
  ].join('\n');
}

/** The commit line changes with every commit, so comparisons ignore it. */
function withoutCommit(text: string): string {
  return text.replace(/"commit": "[0-9a-f]*"/, '"commit": ""');
}

const check = process.argv.includes('--check');
// `list-models --json` prints `{ dense, sparse, multi_vector, rerank }`, four sibling arrays mirroring the four
// tables the CLI's own text output prints; `models` keeps its established name and meaning (the dense list
// alone) below, and `sparseModels`/`multiVectorModels`/`rerankModels` are the other three, so nothing here can
// make `models.length` read as including any of them.
const catalog: {
  dense: Descriptor[];
  sparse: SparseDescriptor[];
  multi_vector: MultiVectorDescriptor[];
  rerank: RerankDescriptor[];
} = JSON.parse(run('cargo', ['run', '-q', '-p', 'candding-cli', '--', 'list-models', '--json']));
const models = catalog.dense;
const sparseModels = catalog.sparse;
const multiVectorModels = catalog.multi_vector;
const rerankModels = catalog.rerank;
const commit = run('git', ['rev-parse', '--short', 'HEAD']).trim();
const json = `${JSON.stringify(
  {
    generated_from: {
      commit,
      entries: models.length,
      sparse_entries: sparseModels.length,
      multi_vector_entries: multiVectorModels.length,
      rerank_entries: rerankModels.length,
    },
    models,
    sparse: sparseModels,
    multi_vector: multiVectorModels,
    rerank: rerankModels,
  },
  null,
  2,
)}\n`;

const readme = readFileSync(README_PATH, 'utf8');
const start = readme.indexOf(START);
const end = readme.indexOf(END);
if ((start === -1) !== (end === -1) || (start !== -1 && end < start)) {
  console.error(`README.md has a malformed ${START}/${END} pair`);
  process.exit(1);
}
const hasTable = start !== -1 && end !== -1;
const nextReadme = hasTable ? `${readme.slice(0, start + START.length)}\n${table(models)}\n${readme.slice(end)}` : readme;

if (check) {
  let current = '';
  try {
    current = readFileSync(JSON_PATH, 'utf8');
  } catch {
    current = '';
  }
  let stale = 0;
  if (withoutCommit(current) !== withoutCommit(json)) {
    console.error('✘ website/public/models.json is stale; run `just docs-models`');
    stale += 1;
  }
  if (hasTable && nextReadme !== readme) {
    console.error('✘ README model table is stale; run `just docs-models`');
    stale += 1;
  }
  if (stale > 0) process.exit(1);
  console.log(
    `✔ models.json matches the registry (${models.length} models, ${sparseModels.length} sparse, ${multiVectorModels.length} multi-vector, ${rerankModels.length} rerank)`,
  );
} else {
  writeFileSync(JSON_PATH, json);
  if (hasTable) writeFileSync(README_PATH, nextReadme);
  console.log(
    `wrote website/public/models.json (${models.length} models, ${sparseModels.length} sparse, ${multiVectorModels.length} multi-vector, ${rerankModels.length} rerank)`,
  );
}
