import { Stat } from '@/components/Stat';
import { catalogStats } from '@/lib/models';

/** The registry numbers as three tiles on the `/docs` overview page; `catalogStats` counts the dense catalog
 * alone (see its own doc comment), so the label says "dense" rather than leaving a reader who has also seen
 * the sparse table on the catalog page wonder whether this count now includes it too. */
export function CatalogStats() {
  const { models, backends, verifiedDtypeRuns } = catalogStats();
  return (
    <div className="not-prose grid grid-cols-1 gap-4 sm:grid-cols-3">
      <Stat value={String(models)} label="verified dense models" />
      <Stat value={String(backends)} label="verified backends" />
      <Stat value={String(verifiedDtypeRuns)} label="verified dtype runs" />
    </div>
  );
}
