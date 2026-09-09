'use client';

import { useLayoutEffect, useRef, useState } from 'react';
import demo from '@/public/demo.json';

interface Demo {
  generated_from: { commit: string; model: string; dtype: string; device: string };
  queries: string[];
  passages: string[];
  scores: number[][];
}

const data = demo as Demo;

/**
 * A query picker and the passages it ranks, with real cosine scores computed by candding at build time.
 * Rows keep their identity across re-ranking and slide to their new position (FLIP), unless the reader
 * prefers reduced motion.
 */
export function SimilarityDemo() {
  const [active, setActive] = useState(0);
  const rows = useRef(new Map<number, HTMLLIElement>());
  const previous = useRef(new Map<number, DOMRect>());

  const scores = data.scores[active];
  const order = data.passages.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const top = order[0];

  useLayoutEffect(() => {
    const reduce = window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    const next = new Map<number, DOMRect>();
    rows.current.forEach((el, id) => next.set(id, el.getBoundingClientRect()));
    if (!reduce) {
      next.forEach((rect, id) => {
        const before = previous.current.get(id);
        const el = rows.current.get(id);
        if (!before || !el) return;
        const dy = before.top - rect.top;
        if (dy === 0) return;
        el.style.transition = 'none';
        el.style.transform = `translateY(${dy}px)`;
        requestAnimationFrame(() => {
          el.style.transition = 'transform 360ms cubic-bezier(0.2, 0.7, 0.2, 1)';
          el.style.transform = '';
        });
      });
    }
    previous.current = next;
  }, [active]);

  return (
    <section aria-labelledby="demo-heading" className="grid gap-8 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] lg:gap-10">
      <div>
        <h2 id="demo-heading" className="text-sm font-medium text-fd-muted-foreground">
          Pick a query
        </h2>
        <ul className="mt-3 flex flex-col">
          {data.queries.map((query, i) => {
            const selected = i === active;
            return (
              <li key={query} className="-ml-px border-l-2 border-transparent" style={selected ? { borderColor: 'var(--cd-accent)' } : undefined}>
                <button
                  type="button"
                  aria-pressed={selected}
                  onClick={() => setActive(i)}
                  className={`py-1.5 pl-4 text-left text-[0.9375rem] leading-snug transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--cd-accent)] ${
                    selected ? 'font-medium text-fd-foreground' : 'text-fd-muted-foreground hover:text-fd-foreground'
                  }`}
                >
                  {query}
                </button>
              </li>
            );
          })}
        </ul>
      </div>

      <div>
        <ol aria-label="Passages ranked by cosine similarity to the selected query" className="flex flex-col gap-4">
          {order.map((id) => {
            const score = scores[id];
            const best = id === top;
            return (
              <li
                key={id}
                ref={(el) => {
                  if (el) rows.current.set(id, el);
                  else rows.current.delete(id);
                }}
                className="will-change-transform"
              >
                <div className="flex items-baseline justify-between gap-4">
                  <p className={`text-[0.9375rem] leading-snug ${best ? 'font-medium text-fd-foreground' : 'text-fd-muted-foreground'}`}>{data.passages[id]}</p>
                  <span className="shrink-0 text-sm tabular-nums text-fd-foreground">{score.toFixed(3)}</span>
                </div>
                <div className="mt-2 h-2 w-full rounded-r bg-[var(--cd-track)]" aria-hidden="true">
                  <div
                    className="h-2 rounded-r transition-[width] duration-300 ease-out motion-reduce:transition-none"
                    style={{ width: `${Math.max(0, Math.min(1, score)) * 100}%`, background: best ? 'var(--cd-accent)' : 'var(--cd-context)' }}
                  />
                </div>
              </li>
            );
          })}
        </ol>
        <p className="mt-6 text-[0.8125rem] leading-relaxed text-fd-muted-foreground">
          Cosine similarity of L2-normalized vectors from <span className="text-fd-foreground">{data.generated_from.model}</span>, embedded by candding
          in {data.generated_from.dtype.toUpperCase()} on the {data.generated_from.device.toUpperCase()} when this page was built.{' '}
          <a href="/docs/testing" className="underline decoration-[var(--cd-accent)] decoration-2 underline-offset-2 hover:text-fd-foreground">
            How these numbers are verified
          </a>
        </p>
      </div>
    </section>
  );
}
