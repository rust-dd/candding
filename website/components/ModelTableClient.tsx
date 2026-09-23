'use client';

import { useMemo, useState } from 'react';
import type {
  ModelDescriptor,
  MultiVectorModelDescriptor,
  RerankModelDescriptor,
  SparseModelDescriptor,
} from '@/lib/models';
import { familyName, orderedDtypes } from '@/lib/models';
import { DtypeCells, DtypeNote } from '@/components/ModelTableShared';
import { MultiVectorModelTable } from '@/components/MultiVectorModelTable';
import { RerankModelTable } from '@/components/RerankModelTable';
import { SparseModelTable } from '@/components/SparseModelTable';
import { StatusBadge } from '@/components/StatusBadge';

export function ModelTableClient({
  models,
  sparseModels,
  multiVectorModels,
  rerankModels,
  filters,
}: {
  models: ModelDescriptor[];
  sparseModels: SparseModelDescriptor[];
  multiVectorModels: MultiVectorModelDescriptor[];
  rerankModels: RerankModelDescriptor[];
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
                  <DtypeCells dtypes={orderedDtypes(m)} backends={m.dtype_backends} defaultDtype={m.default_dtype} />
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
        unsupported, each colored by the dtype&apos;s own Metal status so a processor-only refusal does not read as
        unsupported everywhere; hover a dtype for its own cpu/metal/cuda breakdown.
        <DtypeNote rows={visible} />
      </p>
      {sparseModels.length > 0 ? <SparseModelTable models={sparseModels} /> : null}
      {multiVectorModels.length > 0 ? <MultiVectorModelTable models={multiVectorModels} /> : null}
      {rerankModels.length > 0 ? <RerankModelTable models={rerankModels} /> : null}
    </div>
  );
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
