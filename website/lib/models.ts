import data from '@/public/models.json';

export type Support = 'verified' | 'pending' | 'untested' | 'unsupported';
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

export function familyName(family: string): string {
  return FAMILY_NAMES[family] ?? family;
}

export const DTYPE_NAMES: DtypeName[] = ['f32', 'f16', 'bf16'];

/** All three dtypes, the model's default first and the other two as `DTYPE_NAMES` lists them. */
export function orderedDtypes(m: ModelDescriptor): DtypeName[] {
  return [m.default_dtype, ...DTYPE_NAMES.filter((d) => d !== m.default_dtype)];
}

export interface CatalogStats {
  /** Number of models in the registry snapshot. */
  models: number;
  /** Backends (of CPU, Metal, CUDA) with at least one `verified` entry in the registry snapshot. */
  backends: number;
  /** Count of `verified` cells across `dtypes.f32/f16/bf16` over every model in the registry snapshot. */
  verifiedDtypeRuns: number;
}

const BACKEND_KEYS: (keyof Backends)[] = ['cpu', 'metal', 'cuda'];

/** The three registry numbers the `/docs` overview page shows. */
export function catalogStats(): CatalogStats {
  const models = loadModels();
  const backends = BACKEND_KEYS.filter((key) => models.some((m) => m.backends[key] === 'verified')).length;
  const verifiedDtypeRuns = models.reduce(
    (count, m) => count + DTYPE_NAMES.filter((d) => m.dtypes[d] === 'verified').length,
    0,
  );
  return { models: models.length, backends, verifiedDtypeRuns };
}
