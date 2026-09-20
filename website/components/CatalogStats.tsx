import { Stat } from '@/components/Stat';
import { catalogStats } from '@/lib/models';

/** The registry numbers as tiles on the `/docs` overview page. `catalogStats` counts all three catalogs apart
 * (see its own doc comment), so the first tile says "dense" rather than leaving a reader who has also seen the
 * sparse and multi-vector tables on the catalog page wonder whether it includes those too, and the sparse and
 * multi-vector tiles say "models" without "verified": most of those rows carry real per-device statuses but
 * `Qdrant/bm25` has none to carry, so a single word cannot describe every row in either tile honestly. */
export function CatalogStats() {
  const { models, backends, verifiedDtypeRuns, sparseModels, multiVectorModels } = catalogStats();
  return (
    <div className="not-prose grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
      <Stat value={String(models)} label="verified dense models" />
      <Stat value={String(backends)} label="verified backends" />
      <Stat value={String(verifiedDtypeRuns)} label="verified dtype runs" />
      <Stat value={String(sparseModels)} label="sparse models" />
      <Stat value={String(multiVectorModels)} label="multi-vector models" />
    </div>
  );
}
