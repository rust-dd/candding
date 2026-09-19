import { loadModels, loadSparseModels } from '@/lib/models';
import { ModelTableClient } from '@/components/ModelTableClient';

export interface ModelTableProps {
  /** Restrict to one family, for family pages. */
  family?: string;
  /** Show the family / phase / Metal filter chips, for the catalog page. */
  filters?: boolean;
}

/** `filters` is true only for the catalog page's own `<ModelTable filters />`, never for a family page's
 * `<ModelTable family="..." />`, so it doubles as "this is the whole, unfiltered catalog" — the sparse table
 * loads only there. A family page shows only its own family's dense rows today, and a sparse row's own
 * `family` is not filtered against one, so showing the sparse catalog there too would mean either every
 * family page carries every sparse entry or a second, unrequested per-family sparse filter; neither is part
 * of what this component is asked to render beneath the dense table. */
export function ModelTable({ family, filters = false }: ModelTableProps) {
  const models = loadModels().filter((m) => (family ? m.family === family : true));
  const sparseModels = filters ? loadSparseModels() : [];
  return <ModelTableClient models={models} sparseModels={sparseModels} filters={filters} />;
}
