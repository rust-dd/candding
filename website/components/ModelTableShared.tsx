import type { ReactNode } from 'react';
import type { Backends, DtypeBackendSupport, DtypeName } from '@/lib/models';
import { DTYPE_NAMES } from '@/lib/models';

export interface DtypeRow {
  id: string;
  dtype_backends: DtypeBackendSupport;
}

/** A cell with no axis to check, such as `Qdrant/bm25`'s vocabulary; `candding list-models` prints `n/a` too. */
export function NotApplicable() {
  return (
    <span title="not applicable: this row has no such axis" className="text-fd-muted-foreground">
      n/a
    </span>
  );
}

export function supportLabel(status: string): string {
  return status === 'not_applicable' ? 'n/a' : status;
}

/** Text-only, so three dtypes fit on a line; `not_applicable` (no such axis) is styled apart from `untested`. */
export function dtypeClasses(status: string): string {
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

function dtypeTitle(dtype: DtypeName, row: Backends): string {
  if (row.cpu === 'not_applicable' && row.metal === 'not_applicable' && row.cuda === 'not_applicable') {
    return `${dtype}: n/a`;
  }
  return `${dtype}: cpu=${supportLabel(row.cpu)} metal=${supportLabel(row.metal)} cuda=${supportLabel(row.cuda)}`;
}

/** Styled by each dtype's Metal cell, or a CPU-only refusal would read as unsupported everywhere. */
export function DtypeCells({
  dtypes = DTYPE_NAMES,
  backends,
  defaultDtype,
}: {
  dtypes?: DtypeName[];
  backends: DtypeBackendSupport;
  defaultDtype?: DtypeName;
}) {
  return (
    <>
      {dtypes.map((d, i) => (
        <span
          key={d}
          title={dtypeTitle(d, backends[d])}
          className={`${i > 0 ? 'ml-2 ' : ''}${dtypeClasses(backends[d].metal)}${d === defaultDtype ? ' font-semibold' : ''}`}
        >
          {d}
        </span>
      ))}
    </>
  );
}

function codeList(ids: string[]): ReactNode {
  return ids.map((id, i) => (
    <span key={id}>
      {i === 0 ? '' : i === ids.length - 1 ? ' and ' : ', '}
      <code>{id}</code>
    </span>
  ));
}

/** The table's dtype footnote, built from its rows so it cannot drift from the registry. */
export function DtypeNote({ rows }: { rows: DtypeRow[] }) {
  const processorOnly = DTYPE_NAMES.filter((d) => d !== 'bf16')
    .map((d) => ({
      dtype: d,
      ids: rows
        .filter((m) => m.dtype_backends[d].cpu === 'unsupported' && m.dtype_backends[d].metal === 'verified')
        .map((m) => m.id),
    }))
    .filter(({ ids }) => ids.length > 0);
  const exceptions = rows.filter((m) => m.dtype_backends.bf16.cpu !== 'unsupported');
  const noAxis = exceptions.every((m) => m.dtype_backends.bf16.cpu === 'not_applicable');
  return (
    <>
      {processorOnly.map(({ dtype, ids }) => (
        <span key={dtype}>
          {' '}
          {dtype.toUpperCase()} is refused on the CPU and verified on Metal for {codeList(ids)}.
        </span>
      ))}{' '}
      BF16 is refused on the CPU for every row
      {exceptions.length > 0 ? (
        <>
          {' '}
          except {codeList(exceptions.map((m) => m.id))}
          {noAxis ? `, which ${exceptions.length === 1 ? 'has' : 'have'} no device axis` : null}
        </>
      ) : null}
      : candle has no CPU BF16 matmul.
    </>
  );
}
