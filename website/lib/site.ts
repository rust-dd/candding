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
  description:
    'Embedding models on candle with no ONNX. Dense BERT-family, Qwen3-Embedding, EmbeddingGemma, multilingual XLM-RoBERTa, MPNet, JinaBERT, NomicBERT, ModernBERT and GTE models ship today, with sparse, multi-vector and rerank models beside them, golden-tested against their reference implementations and verified on CPU and Apple Metal; the Constella retrieval family and image models remain on the roadmap.',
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
      license: 'https://www.apache.org/licenses/LICENSE-2.0',
      author: { '@type': 'Person', name: SITE.author },
      applicationCategory: 'DeveloperApplication',
      keywords: [
        'text embeddings',
        'candle',
        'rust',
        'sentence-transformers',
        'vector search',
        'fastembed alternative',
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
