import data from '@/public/models.json';

/** `not_applicable` only ever appears on a sparse row (`Qdrant/bm25` today): there is no device and no numeric
 * format anywhere in its computation, which is a different fact from `untested` ("this could be checked and has
 * not been") and is kept as its own value rather than folded into it. */
export type Support = 'verified' | 'pending' | 'untested' | 'unsupported' | 'not_applicable';
export type DtypeName = 'f32' | 'f16' | 'bf16';

export interface DtypeSupport {
  f32: Support;
  f16: Support;
  bf16: Support;
}

export interface Backends {
  cpu: Support;
  metal: Support;
  cuda: Support;
}

export interface ModelDescriptor {
  id: string;
  family: string;
  dim: number;
  default_max_length: number;
  pooling: string;
  normalize: boolean;
  query_template: string | null;
  passage_template: string | null;
  default_instruction: string | null;
  dense_dirs: string[];
  mrl: boolean;
  layer_norm_after_pooling: boolean;
  license: string;
  size_gb: number;
  gated: boolean;
  phase: number;
  backends: Backends;
  default_dtype: DtypeName;
  dtypes: DtypeSupport;
}

/** Whether a sparse row is a real forward pass over a loaded encoder (`encoded`, every head through `bm42`) or
 * pure scalar and string arithmetic with no model at all (`computed`, `Qdrant/bm25` alone). */
export type SparseComputation = 'encoded' | 'computed';

/** Parallel to `ModelDescriptor`, with no `dim`, `pooling` or `normalize`: a sparse row's width is `vocab_size`
 * and its head decides what pooled and normalized mean. `family` is `null` for a `computed` entry
 * (`Qdrant/bm25` today), which has no encoder to name one for; `weights`, `backends` and `dtypes` still carry a
 * real value for that entry (`no_weights`, and `not_applicable` on every backend and dtype), read as what they
 * mean rather than rewritten, the same choice `candding describe`'s own text output makes. */
export interface SparseModelDescriptor {
  id: string;
  family: string | null;
  head: string;
  vocab_size: number;
  default_max_length: number;
  backends: Backends;
  dtypes: DtypeSupport;
  license: string;
  size_gb: number;
  phase: number;
  weights: string;
  gated: boolean;
  head_source?: string;
  head_revision?: string;
  computation: SparseComputation;
}

export const FAMILY_NAMES: Record<string, string> = {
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

export function loadModels(): ModelDescriptor[] {
  return (data as { models: ModelDescriptor[] }).models;
}

/** The sparse catalog, a second array beside `models` rather than extra rows inside it: registering a sparse
 * entry never touches `models`, so `loadModels().length` keeps meaning the dense count. */
export function loadSparseModels(): SparseModelDescriptor[] {
  return (data as { sparse: SparseModelDescriptor[] }).sparse;
}

export function familyName(family: string): string {
  return FAMILY_NAMES[family] ?? family;
}

export const DTYPE_NAMES: DtypeName[] = ['f32', 'f16', 'bf16'];

/** All three dtypes, the model's default first and the other two as `DTYPE_NAMES` lists them. */
export function orderedDtypes(m: ModelDescriptor): DtypeName[] {
  return [m.default_dtype, ...DTYPE_NAMES.filter((d) => d !== m.default_dtype)];
}

export interface CatalogStats {
  /** Number of models in the dense registry snapshot; `loadSparseModels()`'s own catalog is not part of this
   * count, the same way it is not part of `loadModels()`'s own array. */
  models: number;
  /** Backends (of CPU, Metal, CUDA) with at least one `verified` entry in the registry snapshot. */
  backends: number;
  /** Count of `verified` cells across `dtypes.f32/f16/bf16` over every model in the registry snapshot. */
  verifiedDtypeRuns: number;
  /** Number of rows in the sparse catalog, counted separately because it is a separate list: a sparse row has no
   * `dim` and no `pooling`, and one of them has no device or numeric format at all, so it can be counted but not
   * folded into the dense total or into the two `verified` figures beside it. */
  sparseModels: number;
}

const BACKEND_KEYS: (keyof Backends)[] = ['cpu', 'metal', 'cuda'];

/** The registry numbers the `/docs` overview page shows, dense and sparse counted apart. */
export function catalogStats(): CatalogStats {
  const models = loadModels();
  const backends = BACKEND_KEYS.filter((key) => models.some((m) => m.backends[key] === 'verified')).length;
  const verifiedDtypeRuns = models.reduce(
    (count, m) => count + DTYPE_NAMES.filter((d) => m.dtypes[d] === 'verified').length,
    0,
  );
  return {
    models: models.length,
    backends,
    verifiedDtypeRuns,
    sparseModels: loadSparseModels().length,
  };
}
