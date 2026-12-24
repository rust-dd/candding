import data from '@/public/models.json';

/** `not_applicable`: the row has no such axis at all (`Qdrant/bm25`), which differs from `untested`. */
export type Support = 'verified' | 'pending' | 'untested' | 'unsupported' | 'not_applicable';
export type DtypeName = 'f32' | 'f16' | 'bf16';

export interface Backends {
  cpu: Support;
  metal: Support;
  cuda: Support;
}

/** `registry::DtypeBackendSupport`: a dtype's support can differ by device. */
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

/** `computed` (`Qdrant/bm25`) runs no model, only arithmetic over the text. */
export type SparseComputation = 'encoded' | 'computed';

/** `family` is `null` for a `computed` row, which has no encoder. */
export interface SparseModelDescriptor {
  id: string;
  family: string | null;
  head: string;
  vocab_size: number;
  default_max_length: number;
  backends: Backends;
  dtype_backends: DtypeBackendSupport;
  license: string;
  size_gb: number;
  phase: number;
  weights: string;
  gated: boolean;
  head_source?: string;
  head_revision?: string;
  computation: SparseComputation;
}

/** `mean_by_query_length` divides the late-interaction sum by the query's real row count. */
export type ScoreReduction = 'sum' | 'mean_by_query_length';

/** The row width is `projection_out`; markers and `query_length` are `null` for a head without them (`BAAI/bge-m3`). */
export interface MultiVectorModelDescriptor {
  default_dtype: DtypeName;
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
  position_scheme: PositionScheme | null;
  backends: Backends;
  dtype_backends: DtypeBackendSupport;
  license: string;
  size_gb: number;
  phase: number;
  weights: string;
  gated: boolean;
}

/** A flash XLM-RoBERTa checkpoint's `position_embedding_type`; `null` on every other family's row. */
export type PositionScheme = 'rotary' | 'absolute';

/** What a rerank row's score is: the head's raw logit (`identity`) or a probability after a sigmoid. */
export type ScoreActivation = 'identity' | 'sigmoid';

/** `preserve_query_to_three_quarters` cuts the query to 3/4 of the budget first, then only the document. */
export type PairTruncation = 'longest_first' | 'preserve_query_to_three_quarters';

/** `registry::rerank::RerankHead`'s serde shape. */
export type RerankHead =
  | { kind: 'bert_pooler' }
  | { kind: 'roberta_classification_head' }
  | { kind: 'logit_score'; true_token_id: number; false_token_id: number; unembedding: 'tied' | 'untied' };

export type PromptTemplate = 'qwen3_reranker';

/** `registry::rerank::RerankInput`'s serde shape. */
export type RerankInput =
  | { kind: 'pair'; truncation: PairTruncation }
  | { kind: 'prompt'; template: PromptTemplate; default_instruction: string }
  | { kind: 'windowed'; query_cap: number; overlap: number };

/** `alibi_variant` is `null` where an entry stores none, `position_scheme` outside the flash family. */
export interface RerankModelDescriptor {
  id: string;
  family: string;
  head: RerankHead;
  default_max_length: number;
  score_activation: ScoreActivation;
  input: RerankInput;
  alibi_variant: string | null;
  position_scheme: PositionScheme | null;
  default_dtype: DtypeName;
  backends: Backends;
  dtype_backends: DtypeBackendSupport;
  license: string;
  size_gb: number;
  phase: number;
  weights: string;
  gated: boolean;
}

export const FAMILY_NAMES: Record<string, string> = {
  bert: 'BERT',
  clip: 'CLIP',
  jina_clip: 'Jina CLIP',
  colpali: 'ColPali',
  qwen3: 'Qwen3',
  gemma3: 'Gemma3',
  xlm_roberta: 'XLM-RoBERTa',
  mpnet: 'MPNet',
  t5: 'T5',
  jina_bert: 'JinaBERT',
  nomic_bert: 'NomicBERT',
  modernbert: 'ModernBERT',
  gte_new: 'GTE (new)',
  xlm_roberta_flash: 'XLM-RoBERTa (flash)',
};

export function loadModels(): ModelDescriptor[] {
  return (data as { models: ModelDescriptor[] }).models;
}

export function loadSparseModels(): SparseModelDescriptor[] {
  return (data as { sparse: SparseModelDescriptor[] }).sparse;
}

export function loadMultiVectorModels(): MultiVectorModelDescriptor[] {
  return (data as { multi_vector: MultiVectorModelDescriptor[] }).multi_vector;
}

export function loadRerankModels(): RerankModelDescriptor[] {
  return (data as { rerank: RerankModelDescriptor[] }).rerank;
}

export function familyName(family: string): string {
  return FAMILY_NAMES[family] ?? family;
}

export const DTYPE_NAMES: DtypeName[] = ['f32', 'f16', 'bf16'];

export function orderedDtypes(m: { default_dtype: DtypeName }): DtypeName[] {
  return [m.default_dtype, ...DTYPE_NAMES.filter((d) => d !== m.default_dtype)];
}
