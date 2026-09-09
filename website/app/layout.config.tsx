import type { BaseLayoutProps } from 'fumadocs-ui/layouts/shared';
import { SITE } from '@/lib/site';

const publishedLinks = SITE.published
  ? [
      { text: 'crates.io', url: SITE.crates, external: true },
      { text: 'docs.rs', url: SITE.docsRs, external: true },
    ]
  : [];

export const baseOptions: BaseLayoutProps = {
  nav: {
    title: <span className="font-mono font-semibold">candding</span>,
  },
  links: [
    { text: 'Documentation', url: '/docs', active: 'nested-url' },
    { text: 'Models', url: '/docs/models' },
    ...publishedLinks,
    { text: 'GitHub', url: SITE.repository, external: true },
  ],
  githubUrl: SITE.repository,
};
