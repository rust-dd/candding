#!/usr/bin/env bun
// Serves the production build on a free local port and fails on any internal href or #anchor that does not resolve.
// Run it after `next build`, as `just docs-check` and the docs workflow do.
import { spawn } from 'node:child_process';
import { createServer } from 'node:net';
import { join } from 'node:path';

const SITE = join(import.meta.dir, '..');

function freePort(): Promise<number> {
  return new Promise((resolve, reject) => {
    const probe = createServer();
    probe.once('error', reject);
    probe.listen(0, '127.0.0.1', () => {
      const address = probe.address();
      probe.close(() => (address && typeof address === 'object' ? resolve(address.port) : reject(new Error('no free port'))));
    });
  });
}

function unescape(text: string): string {
  return text
    .replace(/&quot;/g, '"')
    .replace(/&#x27;|&#39;/g, "'")
    .replace(/&lt;/g, '<')
    .replace(/&gt;/g, '>')
    .replace(/&amp;/g, '&');
}

function decode(fragment: string): string {
  try {
    return decodeURIComponent(fragment);
  } catch {
    return fragment;
  }
}

const trimSlash = (path: string) => path.replace(/(.)\/$/, '$1');
const port = await freePort();
const base = `http://127.0.0.1:${port}`;
const server = spawn(join(SITE, 'node_modules', '.bin', 'next'), ['start', '-H', '127.0.0.1', '-p', String(port)], {
  cwd: SITE,
  detached: true,
  stdio: ['ignore', 'ignore', 'inherit'],
});
let exited = false;
const exit = new Promise<void>((resolve) => server.once('exit', () => resolve()));
exit.then(() => (exited = true));

async function get(path: string): Promise<Response | undefined> {
  try {
    return await fetch(base + path);
  } catch {
    return undefined;
  }
}

const broken: string[] = [];
let checked = 0;
let pageCount = 0;
try {
  for (let attempt = 0; !(await get('/sitemap.xml'))?.ok; attempt += 1) {
    if (exited) throw new Error('next start exited before it served the build');
    if (attempt === 300) throw new Error('next start did not answer within 30 seconds');
    await Bun.sleep(100);
  }
  const sitemap = await (await fetch(`${base}/sitemap.xml`)).text();
  const pages = new Map<string, string>();
  for (const [, loc] of sitemap.matchAll(/<loc>([^<]+)<\/loc>/g)) {
    const path = trimSlash(new URL(loc).pathname);
    const response = await get(path);
    if (response?.ok) pages.set(path, await response.text());
    else broken.push(`${path} is in the sitemap and answers ${response?.status ?? 'nothing'}`);
  }
  pageCount = pages.size;
  const ids = new Map<string, Set<string>>();
  for (const [path, html] of pages) ids.set(path, new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => unescape(m[1]))));
  const others = new Map<string, boolean>();
  for (const [page, html] of pages) {
    for (const [, raw] of html.matchAll(/\shref="([^"]+)"/g)) {
      const href = unescape(raw);
      const url = new URL(href, base + page);
      if (url.origin !== base || url.pathname.startsWith('/_next/')) continue;
      checked += 1;
      const path = trimSlash(url.pathname);
      const target = ids.get(path);
      if (!target) {
        const key = url.pathname + url.search;
        if (!others.has(key)) others.set(key, (await get(key))?.ok ?? false);
        if (!others.get(key)) broken.push(`${page} -> ${href}: no such page`);
        continue;
      }
      const fragment = decode(url.hash.slice(1));
      if (fragment && !target.has(fragment)) broken.push(`${page} -> ${href}: no element with id "${fragment}"`);
    }
  }
} finally {
  if (!exited && server.pid) process.kill(-server.pid, 'SIGTERM');
  const stopped = await Promise.race([exit.then(() => true), Bun.sleep(5000).then(() => false)]);
  if (!stopped && server.pid) process.kill(-server.pid, 'SIGKILL');
}

for (const line of broken) console.error(`✘ ${line}`);
if (broken.length > 0) {
  console.error(`\n${broken.length} broken internal link(s) among ${checked} on ${pageCount} pages.`);
  process.exit(1);
}
console.log(`✔ ${pageCount} pages, ${checked} internal links and anchors, none broken`);
