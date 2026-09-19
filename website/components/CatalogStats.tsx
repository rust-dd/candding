import { Stat } from '@/components/Stat';
import { catalogStats } from '@/lib/models';

/** The registry numbers as tiles on the `/docs` overview page. `catalogStats` counts the two catalogs apart (see
 * its own doc comment), so the first tile says "dense" rather than leaving a reader who has also seen the sparse
 * table on the catalog page wonder whether it includes those too, and the sparse tile says "models" without
 * "verified": five of those rows carry real per-device statuses and the sixth has none to carry, so a single
 * word cannot describe both honestly. */
export function CatalogStats() {
  const { models, backends, verifiedDtypeRuns, sparseModels } = catalogStats();
  return (
    <div className="not-prose grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
      <Stat value={String(models)} label="verified dense models" />
      <Stat value={String(backends)} label="verified backends" />
      <Stat value={String(verifiedDtypeRuns)} label="verified dtype runs" />
      <Stat value={String(sparseModels)} label="sparse models" />
    </div>
  );
}
