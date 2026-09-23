import { Stat } from '@/components/Stat';
import { catalogStats } from '@/lib/models';

/** The registry numbers as tiles on the `/docs` overview page. `catalogStats` counts all four catalogs apart
 * (see its own doc comment), so the first tile says "dense" rather than leaving a reader who has also seen the
 * other tables on the catalog page wonder whether it includes those too, and the sparse, multi-vector and rerank
 * tiles say "models" without "verified": their rows' statuses differ by dtype and device, and `Qdrant/bm25` has
 * none to carry, so a single word cannot describe every row in those tiles honestly. */
export function CatalogStats() {
  const { models, backends, verifiedDtypeRuns, sparseModels, multiVectorModels, rerankModels } = catalogStats();
  return (
    <div className="not-prose grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-3">
      <Stat value={String(models)} label="verified dense models" />
      <Stat value={String(backends)} label="verified backends" />
      <Stat value={String(verifiedDtypeRuns)} label="verified dtype runs" />
      <Stat value={String(sparseModels)} label="sparse models" />
      <Stat value={String(multiVectorModels)} label="multi-vector models" />
      <Stat value={String(rerankModels)} label="rerank models" />
    </div>
  );
}
