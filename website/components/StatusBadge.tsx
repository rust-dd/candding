const STYLES: Record<string, string> = {
  verified: 'border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
  stable: 'border-emerald-500/30 bg-emerald-500/15 text-emerald-700 dark:text-emerald-300',
  pending: 'border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300',
  experimental: 'border-amber-500/30 bg-amber-500/15 text-amber-700 dark:text-amber-300',
  untested: 'border-zinc-500/30 bg-zinc-500/15 text-zinc-600 dark:text-zinc-300',
  unsupported: 'border-rose-500/30 bg-rose-500/15 text-rose-700 dark:text-rose-300',
  'in progress': 'border-blue-500/30 bg-blue-500/15 text-blue-700 dark:text-blue-300',
  planned: 'border-sky-500/30 bg-sky-500/15 text-sky-700 dark:text-sky-300',
};

/** The border/background/text classes `StatusBadge` uses for a status value, for callers that render their own element. */
export function statusClasses(value: string): string {
  return STYLES[value] ?? STYLES.untested;
}

export function StatusBadge({ value }: { value: string }) {
  return (
    <span className={`inline-flex items-center rounded-full border px-2 py-0.5 font-mono text-xs ${statusClasses(value)}`}>{value}</span>
  );
}
