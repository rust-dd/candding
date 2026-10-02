import defaultMdxComponents from 'fumadocs-ui/mdx';
import { Tab, Tabs } from 'fumadocs-ui/components/tabs';
import { Callout } from 'fumadocs-ui/components/callout';
import type { MDXComponents } from 'mdx/types';
import { ModelTable } from '@/components/ModelTable';
import { OutputTable } from '@/components/OutputTable';
import { PaperRef } from '@/components/PaperRef';
import { RustExample } from '@/components/RustExample';
import { StatusBadge } from '@/components/StatusBadge';

export function getMDXComponents(components?: MDXComponents): MDXComponents {
  return {
    ...defaultMdxComponents,
    Tab,
    Tabs,
    Callout,
    ModelTable,
    OutputTable,
    PaperRef,
    RustExample,
    StatusBadge,
    ...components,
  };
}
