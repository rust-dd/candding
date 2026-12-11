import { loadModels, loadMultiVectorModels, loadRerankModels, loadSparseModels } from '@/lib/models';
import { ModelTableClient } from '@/components/ModelTableClient';
import { MultiVectorModelTable } from '@/components/MultiVectorModelTable';

export interface ModelTableProps {
  /** Restrict to one family, including families that only produce multi-vector embeddings. */
  family?: string;
  /** Show filter chips and all output tables on the catalog page. */
  filters?: boolean;
}

export function ModelTable({ family, filters = false }: ModelTableProps) {
  const models = loadModels().filter((m) => (family ? m.family === family : true));
  if (family && models.length === 0) {
    const entries = loadMultiVectorModels().filter((m) => m.family === family);
    if (entries.length > 0) return <MultiVectorModelTable models={entries} />;
  }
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
