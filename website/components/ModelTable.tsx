import { loadModels, loadMultiVectorModels, loadRerankModels, loadSparseModels } from '@/lib/models';
import { ModelTableClient } from '@/components/ModelTableClient';

export interface ModelTableProps {
  /** Restrict to one family, for family pages. */
  family?: string;
  /** Show the family / phase / Metal filter chips, for the catalog page. */
  filters?: boolean;
}

/** `filters` is true only for the catalog page's own `<ModelTable filters />`, never for a family page's
 * `<ModelTable family="..." />`, so it doubles as "this is the whole, unfiltered catalog" — the sparse,
 * multi-vector and rerank tables load only there. A family page shows only its own family's dense rows, and no
 * other catalog's row is filtered against one the same way (a sparse row's own `family` can be absent; a
 * multi-vector or rerank row's own `family` would put, say, `BAAI/bge-reranker-base` on the xlm_roberta page
 * beside dense rows that share nothing but a family name with it), so showing those catalogs there too would
 * mean a per-family filter none of their tables is asked to have. */
export function ModelTable({ family, filters = false }: ModelTableProps) {
  const models = loadModels().filter((m) => (family ? m.family === family : true));
  const sparseModels = filters ? loadSparseModels() : [];
  const multiVectorModels = filters ? loadMultiVectorModels() : [];
  const rerankModels = filters ? loadRerankModels() : [];
  return (
    <ModelTableClient
      models={models}
      sparseModels={sparseModels}
      multiVectorModels={multiVectorModels}
      rerankModels={rerankModels}
      filters={filters}
    />
  );
}
