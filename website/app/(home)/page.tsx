import Link from 'next/link';
import { SITE } from '@/lib/site';
import { RustExample } from '@/components/RustExample';
import { SimilarityDemo } from '@/components/SimilarityDemo';

export default function HomePage() {
  return (
    <div className="mx-auto w-full max-w-6xl px-6 pb-24 pt-14 sm:pt-20">
      <div className="grid items-start gap-14 lg:grid-cols-12 lg:gap-16">
        <div className="lg:col-span-5">
          <h1 className="text-4xl font-semibold leading-[1.05] tracking-tight sm:text-5xl">{SITE.tagline}</h1>
          <p className="mt-6 max-w-prose text-lg leading-relaxed text-fd-muted-foreground">{SITE.description}</p>
          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link
              href="/docs/getting-started"
              className="rounded-md bg-fd-primary px-4 py-2.5 text-sm font-medium text-fd-primary-foreground hover:opacity-90 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--cd-accent)]"
            >
              Get started
            </Link>
            <Link
              href="/docs/models"
              className="rounded-md border border-fd-border px-4 py-2.5 text-sm font-medium hover:bg-fd-muted focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-[var(--cd-accent)]"
            >
              Model catalog
            </Link>
            <a
              href={SITE.repository}
              className="px-2 py-2.5 text-sm font-medium text-fd-muted-foreground underline-offset-4 hover:text-fd-foreground hover:underline"
            >
              GitHub
            </a>
          </div>
        </div>
        <div className="lg:col-span-7">
          <SimilarityDemo />
        </div>
      </div>

      <section className="mt-24 max-w-3xl">
        <RustExample path="candding/examples/quickstart.rs" />
        <p className="mt-6 max-w-prose leading-relaxed text-fd-muted-foreground">
          Every model in the{' '}
          <Link href="/docs/models" className="text-fd-foreground underline decoration-[var(--cd-accent)] decoration-2 underline-offset-2">
            catalog
          </Link>{' '}
          is checked against sentence-transformers reference vectors, on CPU or on Apple Metal, and for CPU-to-Metal agreement where both fit, before it is listed. The multilingual encoder families are next on the{' '}
          <Link href="/docs/roadmap" className="text-fd-foreground underline decoration-[var(--cd-accent)] decoration-2 underline-offset-2">
            roadmap
          </Link>
          .
        </p>
      </section>
    </div>
  );
}
