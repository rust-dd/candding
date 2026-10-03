import type { SparseModelDescriptor } from '@/lib/models';
import { DtypeCells, DtypeNote, NotApplicable } from '@/components/ModelTableShared';

/** No family or per-backend columns, as in `candding list-models`: `Qdrant/bm25` has no encoder and no device. */
export function SparseModelTable({ models }: { models: SparseModelDescriptor[] }) {
  return (
    <div className="mt-8">
      <h2 className="mb-3 text-lg font-semibold tracking-tight">Sparse models</h2>
      <div className="overflow-x-auto rounded-lg border border-fd-border">
        <table className="w-full text-sm">
          <thead className="bg-fd-muted text-left">
            <tr>
              <th className="px-3 py-2">Model</th>
              <th className="px-3 py-2">Head</th>
              <th className="px-3 py-2">Vocab</th>
              <th className="px-3 py-2">Max length</th>
              <th className="px-3 py-2">Phase</th>
              <th className="px-3 py-2">Dtypes</th>
              <th className="px-3 py-2">License</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => {
              const computed = m.computation === 'computed';
              return (
                <tr key={m.id} className="border-t border-fd-border">
                  <td className="px-3 py-2 font-mono text-xs">
                    <a className="text-fd-primary hover:underline" href={`https://huggingface.co/${m.id}`}>
                      {m.id}
                    </a>
                  </td>
                  <td className="px-3 py-2 font-mono text-xs">{m.head}</td>
                  <td className="px-3 py-2">{computed ? <NotApplicable /> : m.vocab_size}</td>
                  <td className="px-3 py-2">{computed ? <NotApplicable /> : m.default_max_length}</td>
                  <td className="px-3 py-2">{m.phase}</td>
                  <td className="whitespace-nowrap px-3 py-2 font-mono text-xs">
                    <DtypeCells backends={m.dtype_backends} />
                  </td>
                  <td className="px-3 py-2">{m.license}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-fd-muted-foreground">
        <code>n/a</code> marks an axis that does not exist for that row rather than one nobody has checked yet —{' '}
        <code>Qdrant/bm25</code> has no encoder, no vocabulary and no device or numeric format anywhere in its
        own computation. Dtypes read the same way as in the dense table.
        <DtypeNote rows={models} />
      </p>
    </div>
  );
}
