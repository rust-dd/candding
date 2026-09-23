import type { ReactNode } from 'react';
import type { Backends, DtypeBackendSupport, DtypeName } from '@/lib/models';
import { DTYPE_NAMES } from '@/lib/models';

/** A row of any catalog table, as far as its dtype cells are concerned. */
export interface DtypeRow {
  id: string;
  dtype_backends: DtypeBackendSupport;
}

/** The literal token `candding list-models`'s own text table prints for `Support::NotApplicable`, not the raw
 * `not_applicable` field value: "not applicable" is a status about a real axis nobody checked, and this is a
 * cell with no axis to check at all. */
export function NotApplicable() {
  return (
    <span title="not applicable: this row has no such axis" className="text-fd-muted-foreground">
      n/a
    </span>
  );
}

/** `not_applicable` reads as `n/a` in a tooltip too, the same token the visible `n/a` cells use, rather than
 * the raw snake_case field value. */
export function supportLabel(status: string): string {
  return status === 'not_applicable' ? 'n/a' : status;
}

/** Text-only status styling for the dtype cell: no borders or backgrounds, so three dtypes fit on one line.
 * `not_applicable` (`Qdrant/bm25`'s status; see `Support`) gets its own italic treatment rather than falling
 * through to the same muted style as `untested`: "nobody has checked this yet" and "there is no such axis to
 * check" are different claims. */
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

/** A dtype's tooltip: its cpu/metal/cuda breakdown, or a bare `n/a` for a row with no device axis at all. */
function dtypeTitle(dtype: DtypeName, row: Backends): string {
  if (row.cpu === 'not_applicable' && row.metal === 'not_applicable' && row.cuda === 'not_applicable') {
    return `${dtype}: n/a`;
  }
  return `${dtype}: cpu=${supportLabel(row.cpu)} metal=${supportLabel(row.metal)} cuda=${supportLabel(row.cuda)}`;
}

/** One span per dtype, styled by the dtype's own Metal cell: a processor-only refusal would otherwise read as
 * unsupported everywhere. `defaultDtype` is bold; only the dense catalog has one. */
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

/** The dtype facts every table's footnote states from the rows it shows, so the sentence cannot drift from the
 * registry: each non-BF16 dtype some row refuses on the CPU and verifies on Metal, and BF16's refusal on the CPU,
 * said once for the whole table rather than once per row, naming the rows it does not apply to. */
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
