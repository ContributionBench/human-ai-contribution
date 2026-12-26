// Offline reconstruction only. No endpoint, SDK, transport or API key.
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { spawnSync } from 'node:child_process';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { isDeepStrictEqual } from 'node:util';

const here = dirname(fileURLToPath(import.meta.url));
const hashes = {
  adapter: 'eb93e14bbd4c3579d3437b299ba652de406fd8b5191f8fb7967f7df5c1cadbb4',
  tasks: '04a4e135a5ef05311241f1dfe0c45878473a6f677cea8d6ae34f70cf54056daa',
  writing: 'c04c81d378460a37f93719ebe67fb37bb05d7f2f85395a22c890d94ee7f6fc81',
};
const models = { M: 'gpt-5.4-mini-2026-03-17', L: 'gpt-6-luna', T: 'gpt-6.1-terra', S: 'gpt-6.2-sol' };
const sha = value => createHash('sha256').update(value).digest('hex');
const check = (ok, code) => { if (!ok) throw new Error(code); };

function writing() {
  // Only the frozen design is needed here.
  const code = [
    'import sys,json',
    'sys.path.insert(0,sys.argv[1])',
    'import bridge',
    'sys.stdout.write(json.dumps(bridge.schedule(),ensure_ascii=True,separators=(",",":")))',
  ].join('\n');
  const result = spawnSync('python3', ['-I', '-B', '-c', code, here],
    { maxBuffer: 4 * 1024 * 1024, env: { PATH: process.env.PATH } });
  check(result.status === 0, 'WRITING_DESIGN');
  return result.stdout;
}

// Match Python json.dumps(body).encode() for this fixed schema, including spaces,
// escaped non-ASCII UTF-16 code units and insertion order. No newline in the payload.
export function wireJSON(value) {
  if (typeof value === 'string') {
    return JSON.stringify(value).replace(/[\u007f-\uffff]/g,
      c => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
  }
  if (value === false || Number.isSafeInteger(value)) return JSON.stringify(value);
  check(value && Object.getPrototypeOf(value) === Object.prototype, 'BODY_TYPE');
  return '{' + Object.entries(value).map(([k, v]) => wireJSON(k) + ': ' + wireJSON(v)).join(', ') + '}';
}

async function prepare(trace, taskFile, writingFile) {
  const file = resolve(trace, 'scripts/adapter.mjs');
  check(sha(readFileSync(file)) === hashes.adapter, 'ADAPTER_DIGEST');
  const tasks = readFileSync(taskFile ?? join(here, 'tasks.json'));
  const prose = writingFile ? readFileSync(writingFile) : writing();
  check(sha(tasks) === hashes.tasks && sha(prose) === hashes.writing, 'DESIGN_DIGEST');
  const { buildRequest } = await import(pathToFileURL(file).href);
  const plan = [...JSON.parse(tasks), ...JSON.parse(prose)];
  const seen = new Set();
  const counts = { value: 0, label: 0, writing: 0 };
  const digests = { all: createHash('sha256') };
  const rows = [];
  for (const [panel, id, prompt] of plan) {
    check(Object.hasOwn(counts, panel) && Buffer.byteLength(prompt) < 1100, 'PANEL');
    const codes = panel === 'writing' ? 'LT' : 'MLTS';
    const input_sha256 = sha(prompt);
    for (const code of codes) {
      const model = models[code];
      const max_output_tokens = panel === 'writing' ? 320 : code === 'S' ? 256 : 80;
      const body = buildRequest({ prompt, model, max_output_tokens });
      const expected = { model, input: prompt, store: false, max_output_tokens,
        reasoning: { effort: code === 'S' ? 'low' : 'none' } };
      check(isDeepStrictEqual(body, expected), 'REQUEST_SETTINGS');
      const wire = wireJSON(body);
      const key = JSON.stringify([code, panel, id]);
      check(!seen.has(key), 'DUPLICATE_ID');
      seen.add(key);
      counts[panel]++;
      for (const k of ['all', panel + '.' + code]) {
        digests[k] ??= createHash('sha256');
        digests[k].update(wire).update('\n');
      }
      rows.push({ code, panel, id, input_sha256, body_sha256: sha(wire), wire });
    }
  }
  check(rows.length === 21888 && counts.value === 6144 && counts.label === 12288 && counts.writing === 3456,
    'SCHEDULE_SIZE');
  const body_lines_sha256 = Object.fromEntries(Object.entries(digests).map(([k, h]) => [k, h.digest('hex')]));
  check(body_lines_sha256.all === '04057723e897a67f2a5714686408de4a5047bfc772dff48a4f11a8ac257f20e8',
    'WIRE_DIGEST');
  return { rows, manifest: { hashes, models, total: rows.length, counts, body_lines_sha256 } };
}

async function main() {
  const trace = here;
  const args = process.argv.slice(2);
  let tasks, prose;
  if (args[0] === '--files') {
    args.shift();
    [tasks, prose] = args.splice(0, 2);
    check(tasks && prose, 'FILES');
  }
  const [mode = 'manifest', ...rest] = args;
  check(trace && (mode === 'body' ? rest.length === 3
    : ['manifest', 'records'].includes(mode) && rest.length === 0), 'USAGE');
  const { rows, manifest } = await prepare(trace, tasks, prose);
  if (mode === 'body') {
    const [code, panel, id] = rest;
    const row = rows.find(r => r.code === code && r.panel === panel && r.id === id);
    check(row, 'UNSCHEDULED_ID');
    process.stdout.write(row.wire);
  } else if (mode === 'records') {
    for (const row of rows) process.stdout.write(JSON.stringify(row) + '\n');
  } else {
    console.log(JSON.stringify(manifest, null, 2));
  }
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    await main();
  } catch (error) {
    const code = /^[A-Z_]{1,32}$/.test(error.message) ? error.message : 'FILES_OR_RUNTIME';
    console.error('Offline request reconstruction failed (' + code + '). See ACQUISITION.md.');
    process.exitCode = 1;
  }
}
