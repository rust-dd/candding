import type { MultiVectorModelDescriptor } from '@/lib/models';
import { DtypeCells, DtypeNote, NotApplicable } from '@/components/ModelTableShared';

/** A table of its own, as a multi-vector row has no `dim` or `vocab_size`; columns follow `candding list-models`. */
export function MultiVectorModelTable({ models }: { models: MultiVectorModelDescriptor[] }) {
  return (
    <div className="mt-8">
      <h2 className="mb-3 text-lg font-semibold tracking-tight">Multi-vector models</h2>
      <div className="overflow-x-auto rounded-lg border border-fd-border">
        <table className="w-full text-sm">
          <thead className="bg-fd-muted text-left">
            <tr>
              <th className="px-3 py-2">Model</th>
              <th className="px-3 py-2">Head</th>
              <th className="px-3 py-2">Width</th>
              <th className="px-3 py-2">CLS row</th>
              <th className="px-3 py-2">Normalized</th>
              <th className="px-3 py-2">Score reduction</th>
              <th className="px-3 py-2">Query length</th>
              <th className="px-3 py-2">Max length</th>
              <th className="px-3 py-2">Phase</th>
              <th className="px-3 py-2">Dtypes</th>
              <th className="px-3 py-2">License</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id} className="border-t border-fd-border">
                <td className="px-3 py-2 font-mono text-xs">
                  <a className="text-fd-primary hover:underline" href={`https://huggingface.co/${m.id}`}>
                    {m.id}
                  </a>
                </td>
                <td className="px-3 py-2 font-mono text-xs">{m.head}</td>
                <td className="px-3 py-2 font-mono text-xs">
                  {m.projection_in} → {m.projection_out}
                </td>
                <td className="px-3 py-2">{m.keeps_cls_row ? 'yes' : 'no'}</td>
                <td className="px-3 py-2">{m.normalize ? 'yes' : 'no'}</td>
                <td className="px-3 py-2 font-mono text-xs">{m.score_reduction}</td>
                <td className="px-3 py-2">{m.query_length ?? <NotApplicable />}</td>
                <td className="px-3 py-2">{m.default_max_length}</td>
                <td className="px-3 py-2">{m.phase}</td>
                <td className="whitespace-nowrap px-3 py-2 font-mono text-xs">
                  <DtypeCells backends={m.dtype_backends} />
                </td>
                <td className="px-3 py-2">{m.license}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-fd-muted-foreground">
        <code>width</code> is the projection's input and output row length; <code>n/a</code> in{' '}
        <code>Query length</code> marks a checkpoint whose own head fixes no such length at all, the same way it
        marks a missing axis in the sparse table above. Dtypes read the same way as in the dense table.
        <DtypeNote rows={models} />
      </p>
    </div>
  );
}
