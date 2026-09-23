import type { MultiVectorModelDescriptor } from '@/lib/models';
import { DtypeCells, DtypeNote, NotApplicable } from '@/components/ModelTableShared';

/** The multi-vector catalog, a third table rather than extra rows in either table above: a multi-vector row has
 * no `dim` in the dense sense and no `vocab_size` in the sparse one, and its own count is not part of either
 * other table's total. Columns mirror `candding list-models`'s own multi-vector table — `head`, `width`, `cls`,
 * `norm`, `reduce`, `qlen`, `max_len`, `phase`, `dtypes`, `license` — rather than the dense table's `family`,
 * `dim`, `pooling`, `CPU`/`Metal`/`CUDA` or the sparse table's `vocab`: neither a per-family link nor a
 * per-backend status column has a place here, the same choice the sparse table already made, and `projection
 * bias`, `query marker` and `document marker` stay out of every table in favor of `candding describe`, which is
 * where the dense table's own `mrl`/`query_template` and the sparse table's own `gated` already live instead of
 * a column. `width` is `projection_in -> projection_out`, since neither number alone explains the other; `cls`
 * and `norm` are `keeps_cls_row`/`normalize` read as yes or no, and `qlen` reads `n/a` for `BAAI/bge-m3`, whose
 * own head marks no fixed query length at all, the same `n/a` the sparse table already uses for an axis a row
 * structurally has none of. */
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
