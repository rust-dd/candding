import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { highlight } from 'fumadocs-core/highlight';
import { CodeBlock, Pre } from 'fumadocs-ui/components/codeblock';

export interface RustExampleProps {
  /** Path relative to the workspace root, e.g. `candding/examples/quickstart.rs`. */
  path: string;
  /** Optional 1-based inclusive line range to highlight, e.g. `3-7`. */
  highlight?: string;
}

/** Inlines a compiled example through the same Shiki pipeline fenced blocks use, so it renders identically. */
export async function RustExample({ path, highlight: highlightRange }: RustExampleProps) {
  const filePath = join(process.cwd(), '..', path);
  let source: string;
  try {
    source = readFileSync(filePath, 'utf8');
  } catch {
    return (
      <pre className="rounded-md border border-red-500/40 bg-red-500/5 p-4 text-sm text-red-600">
        {`<RustExample path="${path}" /> — file not found at ${filePath}`}
      </pre>
    );
  }
  return highlight(source.trimEnd(), {
    lang: 'rust',
    meta: highlightRange ? { __raw: `{${highlightRange}}` } : undefined,
    components: {
      pre: (props) => (
        <CodeBlock {...props} title={path}>
          <Pre>{props.children}</Pre>
        </CodeBlock>
      ),
    },
  });
}
