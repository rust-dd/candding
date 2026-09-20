import { loadModels, loadMultiVectorModels, loadSparseModels } from '@/lib/models';
import { ModelTableClient } from '@/components/ModelTableClient';

export interface ModelTableProps {
  /** Restrict to one family, for family pages. */
  family?: string;
  /** Show the family / phase / Metal filter chips, for the catalog page. */
  filters?: boolean;
}

/** `filters` is true only for the catalog page's own `<ModelTable filters />`, never for a family page's
 * `<ModelTable family="..." />`, so it doubles as "this is the whole, unfiltered catalog" — the sparse and
 * multi-vector tables load only there. A family page shows only its own family's dense rows today, and neither
 * a sparse nor a multi-vector row is filtered against one the same way (a sparse row's own `family` can be
 * absent; a multi-vector row's own `family` would put `BAAI/bge-m3`'s multi-vector entry on the xlm_roberta
 * page and both Stanford-ColBERT-style entries on the bert page, beside dense rows that share nothing but a
 * family name with them), so showing either catalog there too would mean a second, unrequested per-family
 * filter neither table is asked to have; neither is part of what this component renders beneath the dense
 * table today. */
export function ModelTable({ family, filters = false }: ModelTableProps) {
  const models = loadModels().filter((m) => (family ? m.family === family : true));
  const sparseModels = filters ? loadSparseModels() : [];
  const multiVectorModels = filters ? loadMultiVectorModels() : [];
  return (
    <ModelTableClient
      models={models}
      sparseModels={sparseModels}
      multiVectorModels={multiVectorModels}
      filters={filters}
    />
  );
}
