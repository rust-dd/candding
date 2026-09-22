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

/** `Backends`' own cpu/metal/cuda triple, once per numeric format instead of once per model: the dense catalog's
 * own axis for a dtype whose support differs by device, mirroring `registry::DtypeBackendSupport` on the Rust
 * side. Dense-only: the sparse and multi-vector rows below still carry the flat `DtypeSupport` both catalogs
 * have always used, because neither needs the finer axis today. */
export interface DtypeBackendSupport {
  f32: Backends;
  f16: Backends;
  bf16: Backends;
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
  dtype_backends: DtypeBackendSupport;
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

/** How a checkpoint's own reference reduces a late-interaction score's sum into the number it actually reports:
 * the plain, unscaled sum (`sum`, both Stanford-ColBERT-style checkpoints' own default) or that sum divided by
 * the query's real row count (`mean_by_query_length`, `BAAI/bge-m3`'s own default). */
export type ScoreReduction = 'sum' | 'mean_by_query_length';

/** Parallel to `ModelDescriptor` and `SparseModelDescriptor`, with different shape fields again: a multi-vector
 * row has no `dim`, `pooling` or `normalize` in the dense sense (its own shape is a projection with an input
 * width, an output width and a bias, not one pooled number) and no `vocab_size` (nothing here indexes a shared
 * vocabulary) — its own width is `projection_out`, the row length every embedding this entry produces carries.
 * `query_marker`/`document_marker`/`query_length` are `null` for `BAAI/bge-m3`, whose own head marks no such
 * contract, not merely unset. */
export interface MultiVectorModelDescriptor {
  id: string;
  family: string;
  head: string;
  default_max_length: number;
  keeps_cls_row: boolean;
  projection_in: number;
  projection_out: number;
  projection_bias: boolean;
  normalize: boolean;
  score_reduction: ScoreReduction;
  query_marker: string | null;
  document_marker: string | null;
  query_length: number | null;
  backends: Backends;
  dtypes: DtypeSupport;
  license: string;
  size_gb: number;
  phase: number;
  weights: string;
  gated: boolean;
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

/** The multi-vector catalog, a third array beside `models` and `loadSparseModels()`'s own rather than extra
 * rows inside either: registering a multi-vector entry never touches the dense or sparse list, so neither
 * `loadModels().length` nor `loadSparseModels().length` changes when this one grows. */
export function loadMultiVectorModels(): MultiVectorModelDescriptor[] {
  return (data as { multi_vector: MultiVectorModelDescriptor[] }).multi_vector;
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
  /** Count of `verified` cells across `dtype_backends.f32/f16/bf16` over every model in the registry snapshot,
   * read through each dtype's own `metal` cell: every dense entry's model-wide Metal status is `verified`, so
   * this cell always carries exactly the flat status the pre-axis `DtypeSupport` used to report, the same count
   * this stat named before the dense catalog gained a per-device breakdown. */
  verifiedDtypeRuns: number;
  /** Number of rows in the sparse catalog, counted separately because it is a separate list: a sparse row has no
   * `dim` and no `pooling`, and one of them has no device or numeric format at all, so it can be counted but not
   * folded into the dense total or into the two `verified` figures beside it. */
  sparseModels: number;
  /** Number of rows in the multi-vector catalog, counted separately again for the same reason: a multi-vector
   * row has no `dim` in the dense sense and no `vocab_size` in the sparse one, so it can be counted but not
   * folded into either of the other two totals. */
  multiVectorModels: number;
}

const BACKEND_KEYS: (keyof Backends)[] = ['cpu', 'metal', 'cuda'];

/** The registry numbers the `/docs` overview page shows, dense, sparse and multi-vector counted apart. */
export function catalogStats(): CatalogStats {
  const models = loadModels();
  const backends = BACKEND_KEYS.filter((key) => models.some((m) => m.backends[key] === 'verified')).length;
  const verifiedDtypeRuns = models.reduce(
    (count, m) => count + DTYPE_NAMES.filter((d) => m.dtype_backends[d].metal === 'verified').length,
    0,
  );
  return {
    models: models.length,
    backends,
    verifiedDtypeRuns,
    sparseModels: loadSparseModels().length,
    multiVectorModels: loadMultiVectorModels().length,
  };
}
