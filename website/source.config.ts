import { defineConfig, defineDocs, frontmatterSchema } from 'fumadocs-mdx/config';
import { z } from 'zod';

const referenceSchema = z.object({
  author: z.string(),
  year: z.number().int(),
  title: z.string(),
  arxiv: z.string().optional(),
  url: z.url().optional(),
});

const canddingFrontmatter = frontmatterSchema.extend({
  category: z.enum(['concept', 'guide', 'family', 'reference', 'comparison', 'roadmap']).optional(),
  status: z.enum(['stable', 'experimental', 'planned']).optional(),
  since: z
    .string()
    .regex(/^\d+\.\d+(\.\d+)?(-[a-z0-9.]+)?$/)
    .optional(),
  family: z
    .enum([
      'bert',
      'clip',
      'jina_clip',
      'colpali',
      'qwen3',
      'gemma3',
      'xlm_roberta',
      'mpnet',
      't5',
      'jina_bert',
      'nomic_bert',
      'modernbert',
      'gte_new',
      'xlm_roberta_flash',
    ])
    .optional(),
  phase: z.number().int().min(0).max(6).optional(),
  references: z.array(referenceSchema).default([]),
});

export const docs = defineDocs({
  dir: 'content/docs',
  docs: {
    schema: canddingFrontmatter,
  },
});

export default defineConfig();
