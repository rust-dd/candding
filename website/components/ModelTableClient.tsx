'use client';

import { useMemo, useState } from 'react';
import type { ModelDescriptor } from '@/lib/models';
import { familyName, verifiedDtypes } from '@/lib/models';
import { StatusBadge } from '@/components/StatusBadge';

export function ModelTableClient({ models, filters }: { models: ModelDescriptor[]; filters: boolean }) {
  const families = useMemo(() => Array.from(new Set(models.map((m) => m.family))).sort(), [models]);
  const phases = useMemo(() => Array.from(new Set(models.map((m) => m.phase))).sort((a, b) => a - b), [models]);
  const [family, setFamily] = useState<string | null>(null);
  const [phase, setPhase] = useState<number | null>(null);
  const [metalOnly, setMetalOnly] = useState(false);

  const visible = models.filter(
    (m) =>
      (family === null || m.family === family) &&
      (phase === null || m.phase === phase) &&
      (!metalOnly || m.backends.metal === 'verified'),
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
          {phases.map((p) => (
            <Chip key={p} active={phase === p} onClick={() => setPhase(phase === p ? null : p)}>
              phase {p}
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
                <td className="px-3 py-2 font-mono text-xs">
                  {verifiedDtypes(m).length === 0 ? (
                    <StatusBadge value="pending" />
                  ) : (
                    verifiedDtypes(m).map((d) => (
                      <span key={d} className={`mr-2 ${d === m.default_dtype ? 'font-semibold text-fd-foreground' : 'text-fd-muted-foreground'}`}>
                        {d}
                      </span>
                    ))
                  )}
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
