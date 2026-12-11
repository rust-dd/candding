import type { MultiVectorModelDescriptor } from '@/lib/models';
import { orderedDtypes } from '@/lib/models';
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
              <th className="px-3 py-2">Keeps first row</th>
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
                  <DtypeCells dtypes={orderedDtypes(m)} backends={m.dtype_backends} defaultDtype={m.default_dtype} />
                </td>
                <td className="px-3 py-2">{m.license}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-fd-muted-foreground">
        Width gives the input and output row lengths. A variable query length appears as <code>n/a</code>.
        The default dtype appears in bold.
        <DtypeNote rows={models} />
      </p>
    </div>
  );
}
