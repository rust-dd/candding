import type {
  PairTruncation,
  PositionScheme,
  PromptTemplate,
  RerankHead,
  RerankInput,
  RerankModelDescriptor,
  ScoreActivation,
} from '@/lib/models';
import { familyName } from '@/lib/models';
import { DtypeCells, DtypeNote } from '@/components/ModelTableShared';

/** What `candding rerank` prints for the row: the head's raw output, or that output after a sigmoid. The cell's
 * tooltip is the serde value `candding list-models`, `describe` and `models.json` print instead of the label. */
const SCORE_LABELS: Record<ScoreActivation, string> = {
  identity: 'raw logit',
  sigmoid: 'probability',
};

const TRUNCATION_LABELS: Record<PairTruncation, string> = {
  longest_first: 'longest first',
  preserve_query_to_three_quarters: 'query capped at 3/4',
};

const TEMPLATE_LABELS: Record<PromptTemplate, string> = {
  qwen3_reranker: 'Qwen3 reranker template',
};

const POSITION_LABELS: Record<PositionScheme, string> = {
  rotary: 'rotary positions',
  absolute: 'learned positions',
};

/** The Family cell's label: the family, and for the flash family how its encoder numbers tokens. */
function familyLabel(m: RerankModelDescriptor): string {
  if (!m.position_scheme) return familyName(m.family);
  return `${familyName(m.family)}, ${POSITION_LABELS[m.position_scheme] ?? m.position_scheme}`;
}

/** The Family cell's tooltip: the family and its position scheme as `candding list-models` prints them. */
function familyTitle(m: RerankModelDescriptor): string {
  return m.position_scheme ? `${m.family}:${m.position_scheme}` : m.family;
}

/** The Head cell's tooltip: the logit-score head's two token ids and its unembedding, which the cell leaves to
 * `candding describe`. */
function headTitle(head: RerankHead): string | undefined {
  if (head.kind !== 'logit_score') return undefined;
  return `true token id ${head.true_token_id}, false token id ${head.false_token_id}, unembedding ${head.unembedding}`;
}

/** The Input cell: the input kind, then what it carries. */
function inputLabel(input: RerankInput): string {
  if (input.kind === 'prompt') return `prompt, ${TEMPLATE_LABELS[input.template] ?? input.template}`;
  if (input.kind === 'windowed') return 'windowed pair, best window';
  return `pair, ${TRUNCATION_LABELS[input.truncation] ?? input.truncation}`;
}

/** The Input cell's tooltip: the kind and its detail as `candding list-models` prints them, and a prompt's default
 * instruction, which the table leaves to `candding describe`. */
function inputTitle(input: RerankInput): string {
  if (input.kind === 'prompt') return `${input.kind}:${input.template} (default instruction: ${input.default_instruction})`;
  if (input.kind === 'windowed') return `${input.kind}:query_cap=${input.query_cap},overlap=${input.overlap}`;
  return `${input.kind}:${input.truncation}`;
}

/** The rerank catalog, a fourth table: a rerank row scores a (query, document) pair rather than embedding one
 * text, so it has no `dim`, `vocab` or `width`. Columns mirror `candding list-models`'s own rerank table, with the
 * family linked to its page the way the dense table links it; `alibi_variant` stays in `candding describe`. */
export function RerankModelTable({ models }: { models: RerankModelDescriptor[] }) {
  return (
    <div className="mt-8">
      <h2 className="mb-3 text-lg font-semibold tracking-tight">Rerank models</h2>
      <div className="overflow-x-auto rounded-lg border border-fd-border">
        <table className="w-full text-sm">
          <thead className="bg-fd-muted text-left">
            <tr>
              <th className="px-3 py-2">Model</th>
              <th className="px-3 py-2">Family</th>
              <th className="px-3 py-2">Head</th>
              <th className="px-3 py-2">Score</th>
              <th className="px-3 py-2">Input</th>
              <th className="px-3 py-2">Max length</th>
              <th className="px-3 py-2">Phase</th>
              <th className="px-3 py-2">Dtypes</th>
              <th className="px-3 py-2">License</th>
            </tr>
          </thead>
          <tbody>
            {models.map((m) => (
              <tr key={m.id} className="border-t border-fd-border">
                <td className="px-3 py-2 font-mono text-xs">
                  <a className="text-fd-primary hover:underline" href={`https://huggingface.co/${m.id}`}>
                    {m.id}
                  </a>
                </td>
                <td className="px-3 py-2" title={familyTitle(m)}>
                  <a className="hover:underline" href={`/docs/models/${m.family}`}>
                    {familyLabel(m)}
                  </a>
                </td>
                <td className="px-3 py-2 font-mono text-xs" title={headTitle(m.head)}>
                  {m.head.kind}
                </td>
                <td className="px-3 py-2" title={m.score_activation}>
                  {SCORE_LABELS[m.score_activation] ?? m.score_activation}
                </td>
                <td className="px-3 py-2" title={inputTitle(m.input)}>
                  {inputLabel(m.input)}
                </td>
                <td className="px-3 py-2">{m.default_max_length}</td>
                <td className="px-3 py-2">{m.phase}</td>
                <td className="whitespace-nowrap px-3 py-2 font-mono text-xs">
                  <DtypeCells backends={m.dtype_backends} defaultDtype={m.default_dtype} />
                </td>
                <td className="px-3 py-2">{m.license}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="mt-2 text-xs text-fd-muted-foreground">
        <code>Score</code> is what <code>candding rerank</code> prints for the row, as the checkpoint&apos;s own
        reference reports it: the head&apos;s raw logit, or a probability after a sigmoid.{' '}
        Input is what the model reads: a <code>prompt</code> is one string rendered from the named template, with an
        instruction, the query and the document in its slots, and a <code>pair</code> is the query and the document as
        the two segments of one pair, cut to the max length by its truncation policy.{' '}
        <code>query capped at 3/4</code> truncates the query to that share of the max length first and only the
        document after it; <code>longest first</code> trims whichever side of the pair is longer. A{' '}
        <code>windowed pair</code> is the query against each window of a document too long for one pair, the document
        scoring its best window; its tooltip gives the query&apos;s cap in ids and the tokens consecutive windows
        share. A flash-family row&apos;s Family cell adds how its encoder numbers tokens, rotary angles or a learned
        table, which its tooltip spells as <code>candding list-models</code> does. Each Score and Input
        cell&apos;s tooltip is the value{' '}
        <code>candding list-models</code> prints for it, such as <code>pair:preserve_query_to_three_quarters</code>, and
        a prompt row&apos;s Input tooltip adds its default instruction; a Head tooltip carries a logit-score head&apos;s
        token ids and unembedding, which <code>candding describe</code> prints.
        Dtypes read the same way as in the dense table, the default dtype in bold.
        <DtypeNote rows={models} />
      </p>
    </div>
  );
}
