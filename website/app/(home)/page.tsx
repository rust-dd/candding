import Link from 'next/link';
import { SITE } from '@/lib/site';
import { InstallCommand } from '@/components/InstallCommand';
import { RustExample } from '@/components/RustExample';
import { SimilarityDemo } from '@/components/SimilarityDemo';

const textLink = 'text-fd-foreground underline decoration-[var(--cd-accent)] decoration-2 underline-offset-2';

export default function HomePage() {
  return (
    <div className="mx-auto w-full max-w-6xl px-6 pb-24 pt-8 sm:pt-20">
      {/* Below lg the demo comes after the lede and the install line after the demo, so a phone shows ranked results first. */}
      <div className="grid grid-cols-1 gap-10 lg:grid-cols-12 lg:grid-rows-[auto_1fr] lg:gap-x-16 lg:gap-y-8">
        <div className="lg:col-span-5 lg:row-start-1">
          <h1 className="text-4xl font-semibold leading-[1.05] tracking-tight sm:text-5xl">{SITE.tagline}</h1>
          <p className="mt-6 max-w-prose text-pretty text-base leading-relaxed text-fd-muted-foreground sm:text-lg">{SITE.lede}</p>
        </div>
        <div className="order-last lg:order-none lg:col-span-5 lg:col-start-1 lg:row-start-2">
          <InstallCommand />
          <div className="mt-5 flex flex-wrap items-center gap-3">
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
          </div>
          <p className="mt-6 text-pretty text-sm text-fd-muted-foreground">
            Next on the{' '}
            <Link href="/docs/roadmap" className={textLink}>
              roadmap
            </Link>
            : image models, then the Constella retrieval family.
          </p>
        </div>
        <div className="lg:col-span-7 lg:col-start-6 lg:row-span-2 lg:row-start-1">
          <SimilarityDemo />
        </div>
      </div>

      <section className="mt-24 max-w-3xl">
        <RustExample path="candding/examples/quickstart.rs" />
        <p className="mt-6 max-w-prose text-pretty leading-relaxed text-fd-muted-foreground">
          Every row in the{' '}
          <Link href="/docs/models" className={textLink}>
            catalog
          </Link>{' '}
          carries a status for each device and dtype, from a golden run against the model&apos;s own reference implementation, which the{' '}
          <Link href="/docs/testing#golden-references" className={textLink}>
            testing page
          </Link>{' '}
          names for every output: sentence-transformers, FlagEmbedding, fastembed, colbert-ai, transformers, or the model card&apos;s or the repository&apos;s own code. Image models and the Constella retrieval family are next on the{' '}
          <Link href="/docs/roadmap" className={textLink}>
            roadmap
          </Link>
          .
        </p>
      </section>
    </div>
  );
}
