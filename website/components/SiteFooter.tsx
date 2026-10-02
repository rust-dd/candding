import { SITE } from '@/lib/site';

const file = (name: string) => `${SITE.repository}/blob/main/${name}`;

const LINKS = [
  { text: 'NOTICE', url: file('NOTICE') },
  { text: 'Changelog', url: file('CHANGELOG.md') },
  ...(SITE.published
    ? [
        { text: 'crates.io', url: SITE.crates },
        { text: 'docs.rs', url: SITE.docsRs },
      ]
    : []),
  { text: 'GitHub', url: SITE.repository },
  { text: 'Report an issue', url: `${SITE.repository}/issues/new` },
];

const linkStyle = 'underline-offset-4 hover:text-fd-foreground hover:underline';

/** WCAG 2.2's 24 by 24 px minimum target, which the sidebar's small text alone does not reach. */
const minimumTarget = 'inline-flex min-h-6 min-w-6 items-center justify-center';

/** The license files, NOTICE, changelog and project links, shared by the home footer and the docs sidebar. */
function ProjectLinks({ className, target = '' }: { className: string; target?: string }) {
  const style = `${linkStyle} ${target}`.trim();
  return (
    <ul className={className}>
      <li>
        <a href={file('LICENSE-APACHE')} className={style}>
          Apache-2.0
        </a>{' '}
        OR{' '}
        <a href={file('LICENSE-MIT')} className={style}>
          MIT
        </a>
      </li>
      {LINKS.map(({ text, url }) => (
        <li key={text}>
          <a href={url} className={style}>
            {text}
          </a>
        </li>
      ))}
    </ul>
  );
}

export function SiteFooter() {
  return (
    <footer className="border-t border-fd-border">
      <nav aria-label="Project" className="mx-auto w-full max-w-6xl px-6 py-8">
        <ProjectLinks className="flex flex-wrap gap-x-6 gap-y-2 text-sm text-fd-muted-foreground" />
      </nav>
    </footer>
  );
}

export function SidebarProjectLinks() {
  return (
    <nav aria-label="Project" className="mt-3 px-1">
      <ProjectLinks
        className="flex flex-wrap gap-x-3 gap-y-1 text-xs text-fd-muted-foreground"
        target={minimumTarget}
      />
    </nav>
  );
}
