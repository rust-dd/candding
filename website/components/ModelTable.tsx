import { loadModels } from '@/lib/models';
import { ModelTableClient } from '@/components/ModelTableClient';

export interface ModelTableProps {
  /** Restrict to one family, for family pages. */
  family?: string;
  /** Show the family / phase / Metal filter chips, for the catalog page. */
  filters?: boolean;
}

export function ModelTable({ family, filters = false }: ModelTableProps) {
  const models = loadModels().filter((m) => (family ? m.family === family : true));
  return <ModelTableClient models={models} filters={filters} />;
}
