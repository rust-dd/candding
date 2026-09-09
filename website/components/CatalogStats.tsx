import { Stat } from '@/components/Stat';
import { catalogStats } from '@/lib/models';

/** The registry numbers as three tiles, shared by the landing page and the overview page. */
export function CatalogStats() {
  const { models, backends, goldenTests } = catalogStats();
  return (
    <div className="not-prose grid grid-cols-1 gap-4 sm:grid-cols-3">
      <Stat value={String(models)} label="verified models" />
      <Stat value={String(backends)} label="backends from one code path" />
      <Stat value={String(goldenTests)} label="golden tests against sentence-transformers" />
    </div>
  );
}
