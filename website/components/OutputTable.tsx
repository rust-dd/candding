import Link from 'next/link';
import { FAMILY_NAMES, familyName, loadModels, loadMultiVectorModels, loadRerankModels, loadSparseModels } from '@/lib/models';

const ORDER = Object.keys(FAMILY_NAMES);

/** Families by model count; a `null` family is `Qdrant/bm25`, which runs no encoder. */
function families(entries: { family: string | null }[]): (string | null)[] {
  const counts = new Map<string | null, number>();
  for (const { family } of entries) counts.set(family, (counts.get(family) ?? 0) + 1);
  const rank = (family: string | null) => (family === null ? ORDER.length : ORDER.indexOf(family));
  return [...counts.keys()].sort((a, b) => (counts.get(b) ?? 0) - (counts.get(a) ?? 0) || rank(a) - rank(b));
}

const ROWS = [
  { output: 'Dense', entries: loadModels(), page: 'Pipeline', href: '/docs/concepts/pipeline' },
  { output: 'Dense image', entries: loadModels().filter((entry) => entry.family === 'clip' || entry.family === 'jina_clip'), page: 'Image embeddings', href: '/docs/api' },
  { output: 'Document page', entries: loadMultiVectorModels().filter((entry) => entry.family === 'colpali'), page: 'Page embeddings', href: '/docs/models/colpali' },
  { output: 'Sparse', entries: loadSparseModels(), page: 'Sparse output', href: '/docs/concepts/sparse' },
  { output: 'Multi-vector', entries: loadMultiVectorModels(), page: 'Multi-vector output', href: '/docs/concepts/multi-vector' },
  { output: 'Rerank', entries: loadRerankModels(), page: 'Rerank output', href: '/docs/concepts/rerank' },
];

export function OutputTable() {
  return (
    <div className="relative my-6 overflow-auto prose-no-margin">
      <table>
        <thead>
          <tr>
            <th>Output</th>
            <th>Models</th>
            <th>Families</th>
            <th>Page</th>
          </tr>
        </thead>
        <tbody>
          {ROWS.map(({ output, entries, page, href }) => (
            <tr key={output}>
              <td className="whitespace-nowrap">{output}</td>
              <td className="tabular-nums">{entries.length}</td>
              <td className="min-w-48">
                {families(entries).map((family, i) => (
                  <span key={family ?? 'none'}>
                    {i > 0 ? ', ' : null}
                    {family === null ? (
                      <>
                        <Link href="/docs/models/bm25">BM25</Link> with no encoder
                      </>
                    ) : (
                      <Link href={`/docs/models/${family}`} className="whitespace-nowrap">
                        {familyName(family)}
                      </Link>
                    )}
                  </span>
                ))}
              </td>
              <td className="whitespace-nowrap">
                <Link href={href}>{page}</Link>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
