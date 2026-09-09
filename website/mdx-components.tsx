import defaultMdxComponents from 'fumadocs-ui/mdx';
import { Tab, Tabs } from 'fumadocs-ui/components/tabs';
import { Callout } from 'fumadocs-ui/components/callout';
import type { MDXComponents } from 'mdx/types';
import { CatalogStats } from '@/components/CatalogStats';
import { ModelTable } from '@/components/ModelTable';
import { PaperRef } from '@/components/PaperRef';
import { RustExample } from '@/components/RustExample';
import { Stat } from '@/components/Stat';
import { StatusBadge } from '@/components/StatusBadge';

export function getMDXComponents(components?: MDXComponents): MDXComponents {
  return {
    ...defaultMdxComponents,
    Tab,
    Tabs,
    Callout,
    CatalogStats,
    ModelTable,
    PaperRef,
    RustExample,
    Stat,
    StatusBadge,
    ...components,
  };
}
