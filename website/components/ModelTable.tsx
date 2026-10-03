import { loadModels, loadMultiVectorModels, loadRerankModels, loadSparseModels } from '@/lib/models';
import { ModelTableClient } from '@/components/ModelTableClient';

export interface ModelTableProps {
  /** Restrict to one family's dense rows, for family pages. */
  family?: string;
  /** The catalog page: filter chips and the sparse, multi-vector and rerank tables, which no family page shows. */
  filters?: boolean;
}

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
