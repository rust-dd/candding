import { Stat } from '@/components/Stat';
import { catalogStats } from '@/lib/models';

/** The registry numbers as three tiles on the `/docs` overview page. */
export function CatalogStats() {
  const { models, backends, verifiedDtypeRuns } = catalogStats();
  return (
    <div className="not-prose grid grid-cols-1 gap-4 sm:grid-cols-3">
      <Stat value={String(models)} label="verified models" />
      <Stat value={String(backends)} label="verified backends" />
      <Stat value={String(verifiedDtypeRuns)} label="verified dtype runs" />
    </div>
  );
}
