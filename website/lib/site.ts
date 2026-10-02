/**
 * Single source of truth for the canonical URLs and copy that feed `<head>`
 * metadata, the sitemap, robots.txt, the OG image and the JSON-LD block.
 */
export const SITE = {
  name: 'candding',
  url: 'https://candding.rust-dd.com',
  repository: 'https://github.com/rust-dd/candding',
  crates: 'https://crates.io/crates/candding',
  docsRs: 'https://docs.rs/candding',
  author: 'Daniel Boros',
  tagline: 'Pure candle embeddings for Rust',
  /** Metadata only: the meta, OG and Twitter description, the JSON-LD and the llms.txt summary. */
  description:
    'Dense, sparse, multi-vector and reranking models in Rust on candle, with no ONNX runtime, each checked against its reference implementation.',
  /** The home page lede under the H1. */
  lede: 'Run dense, sparse, multi-vector and reranking models inside your Rust process, implemented on candle with no ONNX runtime. Every model in the catalog is checked against its reference implementation, with a status for each device and dtype.',
  /** Flip when the crate is on crates.io; gates the crates.io and docs.rs links. */
  published: false,
} as const;

export const structuredData = {
  '@context': 'https://schema.org',
  '@graph': [
    {
      '@type': 'SoftwareSourceCode',
      '@id': `${SITE.url}/#software`,
      name: SITE.name,
      description: SITE.description,
      url: SITE.url,
      codeRepository: SITE.repository,
      programmingLanguage: [{ '@type': 'ComputerLanguage', name: 'Rust' }],
      runtimePlatform: ['Rust'],
      license: ['https://www.apache.org/licenses/LICENSE-2.0', 'https://opensource.org/license/mit'],
      author: { '@type': 'Person', name: SITE.author },
      applicationCategory: 'DeveloperApplication',
      keywords: [
        'text embeddings',
        'candle',
        'rust',
        'sentence-transformers',
        'vector search',
        'metal',
      ].join(', '),
    },
    {
      '@type': 'WebSite',
      '@id': `${SITE.url}/#website`,
      name: `${SITE.name} — ${SITE.tagline}`,
      description: SITE.description,
      url: SITE.url,
      inLanguage: 'en',
      publisher: { '@type': 'Person', name: SITE.author },
    },
  ],
};
