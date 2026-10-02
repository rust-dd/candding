# candding documentation site

Fumadocs + Next.js + MDX, built with Bun, deployed to Vercel at https://candding.rust-dd.com.

## Develop

```bash
cd website
bun install
bun run dev          # http://localhost:3000
```

## Check

```bash
bun run models:check # public/models.json matches the registry
bun run lint:mdx     # frontmatter schema, `since` no later than the crate version, no hard-wrapped paragraphs
bun run audit        # sidebar coverage, RustExample paths, generated data, family pages, no TODO
bun run typecheck
bun run build
bun run links        # after the build: every internal href and #anchor resolves
```

`just docs-check` from the repository root runs all of them. Regenerate the model data with `just docs-models`; never edit `public/models.json` by hand.

## Layout

- `app/` Next App Router: landing, docs, `llms.txt`, `llms-full.txt`, OG image, sitemap, robots
- `content/docs/` MDX pages with `meta.json` sidebars
- `components/` InstallCommand, ModelTable, ModelTableClient, ModelTableShared, MultiVectorModelTable, OutputTable, PaperRef, RerankModelTable, RustExample, SimilarityDemo, SiteFooter, SparseModelTable, StatusBadge
- `lib/site.ts` canonical URLs and copy; `lib/models.ts` the typed loaders for `public/models.json`; `lib/source.ts` the Fumadocs source
- `scripts/` models-json.ts (the catalog data), demo-json.ts and demo-inputs.ts (the landing demo), lint-mdx.ts, docs-audit.ts and link-check.ts
