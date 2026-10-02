import { HomeLayout } from 'fumadocs-ui/layouts/home';
import { IBM_Plex_Sans } from 'next/font/google';
import type { ReactNode } from 'react';
import { baseOptions } from '@/app/layout.config';
import { SiteFooter } from '@/components/SiteFooter';

const plex = IBM_Plex_Sans({ subsets: ['latin'], weight: ['400', '500', '600'], display: 'swap' });

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <>
      <HomeLayout {...baseOptions} className={plex.className}>
        {children}
      </HomeLayout>
      <SiteFooter />
    </>
  );
}
