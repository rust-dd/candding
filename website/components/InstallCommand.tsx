import { highlight } from 'fumadocs-core/highlight';
import { CodeBlock, Pre } from 'fumadocs-ui/components/codeblock';
import { SITE } from '@/lib/site';

const COMMAND = SITE.published ? 'cargo add candding' : `cargo add candding --git \\\n  ${SITE.repository}`;

export async function InstallCommand() {
  const block = await highlight(COMMAND, {
    lang: 'bash',
    components: {
      pre: (props) => (
        <CodeBlock {...props} className="my-0">
          <Pre>{props.children}</Pre>
        </CodeBlock>
      ),
    },
  });
  return (
    <div>
      {block}
      {SITE.published ? (
        <p className="mt-2 text-[0.8125rem] leading-relaxed text-fd-muted-foreground">
          or <code className="text-fd-foreground">candding = &quot;0.1&quot;</code> under <code>[dependencies]</code>
        </p>
      ) : null}
    </div>
  );
}
