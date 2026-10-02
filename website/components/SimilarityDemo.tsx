'use client';

import Link from 'next/link';
import { useLayoutEffect, useRef, useState } from 'react';
import demo from '@/public/demo.json';
import { SITE } from '@/lib/site';

interface Demo {
  generated_from: { commit: string; model: string; rerank_model: string; dtype: string; device: string };
  queries: string[];
  passages: string[];
  scores: number[][];
  rerank_scores: number[][];
}

type Mode = 'cosine' | 'rerank';

const data = demo as Demo;
const { commit, dtype, device } = data.generated_from;

const MODES: { id: Mode; label: string; model: string; ranking: string }[] = [
  { id: 'cosine', label: 'Embedding cosine', model: data.generated_from.model, ranking: 'cosine similarity' },
  { id: 'rerank', label: 'Reranker score', model: data.generated_from.rerank_model, ranking: 'reranker score' },
];

const matrix = (mode: Mode) => (mode === 'cosine' ? data.scores : data.rerank_scores);

const format = (mode: Mode, score: number) => (mode === 'cosine' ? score.toFixed(3) : score.toFixed(2).replace('-', '−'));

/** Bar lengths from 0 to 1: a cosine as it is, a reranker logit between its query's lowest and highest score. */
function lengths(mode: Mode, scores: number[]): number[] {
  if (mode === 'cosine') return scores.map((s) => Math.max(0, Math.min(1, s)));
  const min = Math.min(...scores);
  const span = Math.max(...scores) - min || 1;
  return scores.map((s) => (s - min) / span);
}

const focusRing = 'focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--cd-accent)]';

/** A Hugging Face id that moves to the next line whole, and wraps after its slash only when a line cannot hold it. */
function ModelId({ id }: { id: string }) {
  const [owner, name] = id.split('/');
  return (
    <span className="inline-block max-w-full">
      <span className="whitespace-nowrap">{owner}/</span>
      <wbr />
      <span className="whitespace-nowrap">{name}</span>
    </span>
  );
}

/**
 * Five queries ranked against six passages by candding's own output in `public/demo.json`, by cosine or by reranker
 * score; rows slide to their new place on a re-rank (FLIP) unless the reader prefers reduced motion.
 */
export function SimilarityDemo() {
  const [active, setActive] = useState(0);
  const [mode, setMode] = useState<Mode>('cosine');
  const [announcement, setAnnouncement] = useState('');
  const rows = useRef(new Map<number, HTMLLIElement>());
  const previous = useRef(new Map<number, DOMRect>());

  const scores = matrix(mode)[active];
  const bars = lengths(mode, scores);
  const order = data.passages.map((_, i) => i).sort((a, b) => scores[b] - scores[a]);
  const top = order[0];
  const current = MODES.find((m) => m.id === mode) ?? MODES[0];

  function pick(query: number, next: Mode) {
    setActive(query);
    setMode(next);
    const row = matrix(next)[query];
    const best = row.indexOf(Math.max(...row));
    const by = MODES.find((m) => m.id === next)?.ranking;
    setAnnouncement(`Top match for "${data.queries[query]}" by ${by}: ${data.passages[best]} ${format(next, row[best])}`);
  }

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
  }, [active, mode]);

  return (
    <section aria-labelledby="demo-heading">
      <h2 id="demo-heading" className="text-base font-medium leading-snug text-fd-foreground">
        Scores computed by candding with <ModelId id={current.model} />
      </h2>
      <div className="mt-5 grid grid-cols-1 gap-6 lg:mt-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)] lg:gap-10">
        <div>
          <p id="demo-queries" className="text-sm font-medium text-fd-muted-foreground">
            Pick a query
          </p>
          {/* Below lg the queries scroll sideways; inline-size containment keeps them from widening the page. */}
          <ul
            aria-labelledby="demo-queries"
            className="-mx-6 mt-3 flex snap-x scroll-px-6 gap-2 overflow-x-auto px-6 [contain:inline-size] lg:mx-0 lg:flex-col lg:gap-0 lg:overflow-visible lg:px-0 lg:[contain:none]"
          >
            {data.queries.map((query, i) => {
              const selected = i === active;
              return (
                <li key={query} className={`shrink-0 snap-start lg:-ml-px lg:border-l-2 ${selected ? 'lg:border-[var(--cd-accent)]' : 'lg:border-transparent'}`}>
                  <button
                    type="button"
                    aria-pressed={selected}
                    onClick={() => pick(i, mode)}
                    className={`min-h-11 whitespace-nowrap rounded-full border px-4 text-left text-[0.9375rem] leading-snug transition-colors lg:min-h-0 lg:whitespace-normal lg:rounded-none lg:border-0 lg:py-1.5 lg:pl-4 lg:pr-0 ${focusRing} ${
                      selected ? 'border-[var(--cd-accent)] font-medium text-fd-foreground' : 'border-fd-border text-fd-muted-foreground hover:text-fd-foreground'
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
          <div role="group" aria-label="Score with" className="flex gap-6">
            {MODES.map(({ id, label }) => {
              const selected = id === mode;
              return (
                <button
                  key={id}
                  type="button"
                  aria-pressed={selected}
                  onClick={() => pick(active, id)}
                  className={`min-h-11 border-b-2 text-sm transition-colors lg:min-h-0 lg:pb-1.5 ${focusRing} ${
                    selected ? 'border-[var(--cd-accent)] font-medium text-fd-foreground' : 'border-transparent text-fd-muted-foreground hover:text-fd-foreground'
                  }`}
                >
                  {label}
                </button>
              );
            })}
          </div>
          <ol aria-label={`Passages ranked by ${current.ranking} for the selected query`} className="mt-5 flex flex-col gap-4">
            {order.map((id) => {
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
                    <span className="shrink-0 text-sm tabular-nums text-fd-foreground">{format(mode, scores[id])}</span>
                  </div>
                  <div className="mt-2 h-2 w-full rounded-r bg-[var(--cd-track)]" aria-hidden="true">
                    <div
                      className="h-2 rounded-r transition-[width] duration-300 ease-out motion-reduce:transition-none"
                      style={{ width: `${bars[id] * 100}%`, background: best ? 'var(--cd-accent)' : 'var(--cd-context)' }}
                    />
                  </div>
                </li>
              );
            })}
          </ol>
          <p className="mt-6 text-[0.8125rem] leading-relaxed text-fd-muted-foreground">
            {mode === 'cosine' ? 'Cosine similarity of the L2-normalized vectors' : 'Raw logits of the cross-encoder'}, in {dtype.toUpperCase()} on the{' '}
            {device.toUpperCase()}, from <code>just docs-demo</code> at commit{' '}
            <a href={`${SITE.repository}/commit/${commit}`} className="font-mono underline decoration-[var(--cd-accent)] decoration-2 underline-offset-2 hover:text-fd-foreground">
              {commit.slice(0, 7)}
            </a>
            .{mode === 'rerank' ? ' Higher is more relevant; only the order within a query matters, and its bars run from its lowest score to its highest.' : ''}{' '}
            <Link href="/docs/testing" className="underline decoration-[var(--cd-accent)] decoration-2 underline-offset-2 hover:text-fd-foreground">
              How these numbers are verified
            </Link>
          </p>
          <p className="sr-only" aria-live="polite" aria-atomic="true">
            {announcement}
          </p>
        </div>
      </div>
    </section>
  );
}
