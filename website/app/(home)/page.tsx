import Link from 'next/link';
import { SITE } from '@/lib/site';
import { GOLDEN_TESTS_PER_MODEL, loadModels } from '@/lib/models';
import { Stat } from '@/components/Stat';
import { RustExample } from '@/components/RustExample';

const FEATURES = [
  {
    title: 'No ONNX anywhere',
    body: 'Every architecture is written on candle-core and candle-nn in this crate. No runtime downloads, no exported graphs, no candle-transformers dependency.',
  },
  {
    title: 'One code path, three backends',
    body: 'Model code has no backend branches. CPU, Apple Metal and NVIDIA CUDA run the same forward; only the attention kernel switches.',
  },
  {
    title: 'Verified, not assumed',
    body: 'Each registered model passes golden tests against sentence-transformers references: cosine at least 0.9999 and max-abs at most 1e-4 in F32, plus batch, norm, truncation and STS checks.',
  },
  {
    title: 'The fastembed surface and beyond',
    body: 'The model list follows fastembed and adds the decoder families it lacks, starting with Qwen3-Embedding and EmbeddingGemma on the roadmap.',
  },
  {
    title: 'Templates and Matryoshka built in',
    body: 'Query and passage templates, instruction prompts and dimension truncation are descriptor data, applied the same way the reference implementation applies them.',
  },
  {
    title: 'A CLI for the loop',
    body: 'Fetch weights through the Hugging Face CLI, embed from the shell, print token counts, and benchmark batch sizes on any device.',
  },
];

export default function HomePage() {
  const models = loadModels();
  return (
    <main className="flex flex-1 flex-col items-center px-6 py-20 text-center">
      <p className="mb-4 font-mono text-sm uppercase tracking-widest text-fd-muted-foreground">Rust · candle · Metal · CUDA</p>
      <h1 className="text-5xl font-bold tracking-tight sm:text-6xl">{SITE.tagline}</h1>
      <p className="mt-6 max-w-2xl text-lg text-fd-muted-foreground">{SITE.description}</p>

      <div className="mt-10 flex flex-wrap items-center justify-center gap-4">
        <Link href="/docs/getting-started" className="rounded-lg bg-fd-primary px-5 py-3 text-sm font-medium text-fd-primary-foreground shadow hover:opacity-90">
          Get started
        </Link>
        <Link href="/docs/models" className="rounded-lg border border-fd-border px-5 py-3 text-sm font-medium hover:bg-fd-muted">
          Model catalog
        </Link>
        <a href={SITE.repository} className="rounded-lg border border-fd-border px-5 py-3 text-sm font-medium hover:bg-fd-muted">
          GitHub
        </a>
      </div>

      <section className="mt-16 grid w-full max-w-3xl grid-cols-1 gap-4 sm:grid-cols-3">
        <Stat value={String(models.length)} label="verified models" />
        <Stat value="3" label="backends from one code path" />
        <Stat value={String(models.length * GOLDEN_TESTS_PER_MODEL)} label="golden tests against sentence-transformers" />
      </section>

      <section className="mt-16 w-full max-w-3xl text-left">
        <RustExample path="candding/examples/quickstart.rs" />
      </section>

      <section className="mt-16 grid w-full max-w-5xl grid-cols-1 gap-6 text-left sm:grid-cols-2 lg:grid-cols-3">
        {FEATURES.map((feature) => (
          <div key={feature.title} className="rounded-xl border border-fd-border bg-fd-card p-6 shadow-sm">
            <h2 className="font-semibold">{feature.title}</h2>
            <p className="mt-2 text-sm text-fd-muted-foreground">{feature.body}</p>
          </div>
        ))}
      </section>
    </main>
  );
}
