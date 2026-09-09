import type { MetadataRoute } from 'next';
import { source } from '@/lib/source';
import { SITE } from '@/lib/site';

/** Hubs first: the docs root, then getting started and the model catalog, then everything else. */
function priorityFor(url: string): number {
  if (url === '/docs') return 0.9;
  if (url === '/docs/getting-started' || url.startsWith('/docs/models')) return 0.8;
  return 0.7;
}

export default function sitemap(): MetadataRoute.Sitemap {
  const lastModified = new Date();
  const home = { url: SITE.url, lastModified, changeFrequency: 'weekly' as const, priority: 1 };
  const pages = source.getPages().map((page) => ({
    url: new URL(page.url, SITE.url).toString(),
    lastModified,
    changeFrequency: 'weekly' as const,
    priority: priorityFor(page.url),
  }));
  return [home, ...pages];
}
