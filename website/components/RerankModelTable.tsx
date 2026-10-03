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

function familyLabel(m: RerankModelDescriptor): string {
  if (!m.position_scheme) return familyName(m.family);
  return `${familyName(m.family)}, ${POSITION_LABELS[m.position_scheme] ?? m.position_scheme}`;
}

/** As `candding list-models` prints it. */
function familyTitle(m: RerankModelDescriptor): string {
  return m.position_scheme ? `${m.family}:${m.position_scheme}` : m.family;
}

function headTitle(head: RerankHead): string | undefined {
  if (head.kind !== 'logit_score') return undefined;
  return `true token id ${head.true_token_id}, false token id ${head.false_token_id}, unembedding ${head.unembedding}`;
}

function inputLabel(input: RerankInput): string {
  if (input.kind === 'prompt') return `prompt, ${TEMPLATE_LABELS[input.template] ?? input.template}`;
  if (input.kind === 'windowed') return 'windowed pair, best window';
  return `pair, ${TRUNCATION_LABELS[input.truncation] ?? input.truncation}`;
}

/** As `candding list-models` prints it, plus a prompt's default instruction. */
function inputTitle(input: RerankInput): string {
  if (input.kind === 'prompt') return `${input.kind}:${input.template} (default instruction: ${input.default_instruction})`;
  if (input.kind === 'windowed') return `${input.kind}:query_cap=${input.query_cap},overlap=${input.overlap}`;
  return `${input.kind}:${input.truncation}`;
}

/** Columns follow `candding list-models`; a rerank row scores a pair, so it has no `dim`, `vocab` or `width`. */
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
        Tooltips give the values <code>candding list-models</code> prints, and the{' '}
        <a className="text-fd-primary hover:underline" href="/docs/concepts/rerank">
          rerank page
        </a>{' '}
        explains each score and input. Dtypes read the same way as in the dense table.
        <DtypeNote rows={models} />
      </p>
    </div>
  );
}
