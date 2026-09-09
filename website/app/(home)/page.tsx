import Link from 'next/link';
import { SITE } from '@/lib/site';

export default function HomePage() {
  return (
    <main className="flex flex-1 flex-col items-center justify-center px-6 py-20 text-center">
      <p className="mb-4 font-mono text-sm uppercase tracking-widest text-fd-muted-foreground">Rust · candle · Metal · CUDA</p>
      <h1 className="text-5xl font-bold tracking-tight sm:text-6xl">{SITE.name}</h1>
      <p className="mt-6 max-w-2xl text-lg text-fd-muted-foreground">{SITE.description}</p>
      <div className="mt-10 flex flex-wrap items-center justify-center gap-4">
        <Link href="/docs" className="rounded-lg bg-fd-primary px-5 py-3 text-sm font-medium text-fd-primary-foreground shadow hover:opacity-90">
          Read the docs
        </Link>
        <a href={SITE.repository} className="rounded-lg border border-fd-border px-5 py-3 text-sm font-medium hover:bg-fd-muted">
          GitHub
        </a>
      </div>
    </main>
  );
}
