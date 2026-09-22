'use client';

import { useMemo, useState } from 'react';
import type { ModelDescriptor, MultiVectorModelDescriptor, SparseModelDescriptor } from '@/lib/models';
import { DTYPE_NAMES, familyName, orderedDtypes } from '@/lib/models';
import { StatusBadge } from '@/components/StatusBadge';

export function ModelTableClient({
  models,
  sparseModels,
  multiVectorModels,
  filters,
}: {
  models: ModelDescriptor[];
  sparseModels: SparseModelDescriptor[];
  multiVectorModels: MultiVectorModelDescriptor[];
  filters: boolean;
}) {
  const families = useMemo(() => Array.from(new Set(models.map((m) => m.family))).sort(), [models]);
  const [family, setFamily] = useState<string | null>(null);
  const [metalOnly, setMetalOnly] = useState(false);

  const visible = models.filter(
    (m) => (family === null || m.family === family) && (!metalOnly || m.backends.metal === 'verified'),
  );

  return (
    <div className="not-prose my-6">
      {filters ? (
        <div className="mb-3 flex flex-wrap gap-2 text-sm">
          {families.map((f) => (
            <Chip key={f} active={family === f} onClick={() => setFamily(family === f ? null : f)}>
              {familyName(f)}
            </Chip>
          ))}
          <Chip active={metalOnly} onClick={() => setMetalOnly(!metalOnly)}>
            verified on Metal
          </Chip>
        </div>
      ) : null}
      <div className="overflow-x-auto rounded-lg border border-fd-border">
        <table className="w-full text-sm">
          <thead className="bg-fd-muted text-left">
            <tr>
              <th className="px-3 py-2">Model</th>
              <th className="px-3 py-2">Family</th>
              <th className="px-3 py-2">Dim</th>
              <th className="px-3 py-2">Pooling</th>
              <th className="px-3 py-2">Max length</th>
              <th className="px-3 py-2">Dtypes</th>
              <th className="px-3 py-2">CPU</th>
              <th className="px-3 py-2">Metal</th>
              <th className="px-3 py-2">CUDA</th>
              <th className="px-3 py-2">License</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((m) => (
              <tr key={m.id} className="border-t border-fd-border">
                <td className="px-3 py-2 font-mono text-xs">
                  <a className="text-fd-primary hover:underline" href={`https://huggingface.co/${m.id}`}>
                    {m.id}
                  </a>
                </td>
                <td className="px-3 py-2">
                  <a className="hover:underline" href={`/docs/models/${m.family}`}>
                    {familyName(m.family)}
                  </a>
                </td>
                <td className="px-3 py-2">{m.dim}</td>
                <td className="px-3 py-2 font-mono text-xs">{m.pooling}</td>
                <td className="px-3 py-2">{m.default_max_length}</td>
                <td className="whitespace-nowrap px-3 py-2 font-mono text-xs">
                  {orderedDtypes(m).map((d, i) => {
                    const row = m.dtype_backends[d];
                    return (
                      <span
                        key={d}
                        title={`${d}: cpu=${row.cpu} metal=${row.metal} cuda=${row.cuda}`}
                        className={`${i > 0 ? 'ml-2 ' : ''}${dtypeClasses(row.metal)}${d === m.default_dtype ? ' font-semibold' : ''}`}
                      >
                        {d}
                      </span>
                    );
                  })}
                </td>
                <td className="px-3 py-2"><StatusBadge value={m.backends.cpu} /></td>
                <td className="px-3 py-2"><StatusBadge value={m.backends.metal} /></td>
                <td className="px-3 py-2"><StatusBadge value={m.backends.cuda} /></td>
                <td className="px-3 py-2">{m.license}</td>
              </tr>
            ))}
            {visible.length === 0 ? (
              <tr>
                <td className="px-3 py-6 text-center text-fd-muted-foreground" colSpan={10}>
                  No model matches these filters.
                </td>
              </tr>
            ) : null}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-fd-muted-foreground">
        Dtypes: bold is the default the builder loads; plain text is verified, muted is untested, struck through is
        unsupported — colored by the dtype&apos;s own Metal status, since a processor-only refusal
        (jina-embeddings-v2-base-de&apos;s and -base-zh&apos;s own f16, refused on the CPU and verified on Metal) would
        otherwise read as unsupported everywhere; hover a dtype for its own cpu/metal/cuda breakdown.
      </p>
      {sparseModels.length > 0 ? <SparseTable models={sparseModels} /> : null}
      {multiVectorModels.length > 0 ? <MultiVectorTable models={multiVectorModels} /> : null}
    </div>
  );
}

/** The sparse catalog, a second table rather than extra rows in the one above: a sparse row has no `dim`,
 * `pooling` or `normalize`, and its own count is not part of the dense table's own total. Columns mirror
 * `candding list-models`'s own sparse table — `head`, `vocab`, `max_len`, `phase`, `dtypes`, `license` — rather
 * than the dense table's `family`, `dim`, `pooling`, `CPU`/`Metal`/`CUDA`: neither `family` nor a per-backend
 * status has a column here, the same choice the CLI's own table already made, since `Qdrant/bm25` has no
 * encoder to name a family for and no device its computation ever touches. */
function SparseTable({ models }: { models: SparseModelDescriptor[] }) {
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
                    {DTYPE_NAMES.map((d, i) => (
                      <span
                        key={d}
                        title={`${d}: ${supportLabel(m.dtypes[d])}`}
                        className={`${i > 0 ? 'ml-2 ' : ''}${dtypeClasses(m.dtypes[d])}`}
                      >
                        {d}
                      </span>
                    ))}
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
        own computation.
      </p>
    </div>
  );
}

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
function MultiVectorTable({ models }: { models: MultiVectorModelDescriptor[] }) {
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
                  {DTYPE_NAMES.map((d, i) => (
                    <span
                      key={d}
                      title={`${d}: ${supportLabel(m.dtypes[d])}`}
                      className={`${i > 0 ? 'ml-2 ' : ''}${dtypeClasses(m.dtypes[d])}`}
                    >
                      {d}
                    </span>
                  ))}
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
        marks a missing axis in the sparse table above.
      </p>
    </div>
  );
}

/** The literal token `candding list-models`'s own text table prints for `Support::NotApplicable`, not the raw
 * `not_applicable` field value: "not applicable" is a status about a real axis nobody checked, and this is a
 * cell with no axis to check at all. */
function NotApplicable() {
  return (
    <span title="not applicable: this row has no such axis" className="text-fd-muted-foreground">
      n/a
    </span>
  );
}

/** `not_applicable` reads as `n/a` in a tooltip too, the same token the visible `n/a` cells use, rather than
 * the raw snake_case field value. */
function supportLabel(status: string): string {
  return status === 'not_applicable' ? 'n/a' : status;
}

function Chip({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      type="button"
      aria-pressed={active}
      onClick={onClick}
      className={`rounded-full border px-3 py-1 ${active ? 'border-fd-primary bg-fd-primary text-fd-primary-foreground' : 'border-fd-border hover:bg-fd-muted'}`}
    >
      {children}
    </button>
  );
}

/** Text-only status styling for the dtype cell: no borders or backgrounds, so three dtypes fit on one line.
 * `not_applicable` (a sparse-only status; see `Support`) gets its own italic treatment rather than falling
 * through to the same muted style as `untested`: "nobody has checked this yet" and "there is no such axis to
 * check" are different claims, and only the dense table's `untested` default ever needs to say the first one. */
function dtypeClasses(status: string): string {
  switch (status) {
    case 'verified':
      return 'text-fd-foreground';
    case 'pending':
      return 'text-amber-700 dark:text-amber-300';
    case 'unsupported':
      return 'text-rose-700 line-through dark:text-rose-300';
    case 'not_applicable':
      return 'italic text-fd-muted-foreground/60';
    default:
      return 'text-fd-muted-foreground';
  }
}
