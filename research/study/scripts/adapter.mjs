// Offline transformations only. No HTTP, environment reads or SDK needed.
import { isDeepStrictEqual } from 'node:util';
import { resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

export const MODELS = Object.freeze([
  'gpt-5.4-mini-2026-03-17', 'gpt-6-luna', 'gpt-6.1-terra', 'gpt-6.2-sol',
]);
const check = valid => { if (!valid) throw new Error('TRACE_RESPONSES_SCHEMA'); };
const object = x => x !== null && typeof x === 'object' && !Array.isArray(x);
const count = x => Number.isSafeInteger(x) && x >= 0;

function clean(value, max = 20000) {
  check(typeof value === 'string' && value.length <= max && !value.includes('\0') &&
    Buffer.from(value).toString('utf8') === value &&
    !/(?:\bsk-[A-Za-z0-9_-]{16,}|\bbearer\s+\S{12,}|\bOPENAI_API_KEY\s*=)/i.test(value));
  return value;
}

/** Exact stand-alone study body. Never pass through arbitrary extra API parameters. */
export function buildRequest(spec) {
  check(object(spec) && Object.keys(spec).every(k => ['model', 'prompt', 'max_output_tokens'].includes(k)));
  const { prompt, model, max_output_tokens } = spec;
  check(MODELS.includes(model) && clean(prompt).trim() &&
    count(max_output_tokens) && max_output_tokens >= 16 && max_output_tokens <= 1024);
  return {
    model, input: prompt, store: false, max_output_tokens,
    reasoning: { effort: model === 'gpt-6.2-sol' ? 'low' : 'none' },
  };
}

/** Separate website profile. Only the calling server supplies its role instruction. */
export function buildTraceRequest(spec, instructions) {
  check(clean(instructions, 4000).trim());
  return { ...buildRequest(spec), instructions };
}

/** Fail closed on request drift before sending or assigning an output to a request. */
export function validateRequest(request) {
  check(object(request));
  const spec = { model: request.model, prompt: request.input, max_output_tokens: request.max_output_tokens };
  const canonical = Object.hasOwn(request, 'instructions')
    ? buildTraceRequest(spec, request.instructions) : buildRequest(spec);
  check(isDeepStrictEqual(request, canonical));
  return canonical;
}

/** Parse raw Responses JSON. Only visible assistant text counts as a candidate. */
export function parseResponse({ request, response }) {
  const body = validateRequest(request);
  check(object(response) && response.model === body.model);
  const { status, usage, incomplete_details: details } = response;
  check(['completed', 'incomplete', 'failed', 'cancelled', 'queued', 'in_progress'].includes(status));
  check(response.store == null || response.store === false);
  check(response.max_output_tokens == null || response.max_output_tokens === body.max_output_tokens);
  check(response.reasoning?.effort == null || response.reasoning.effort === body.reasoning.effort);
  check(status === 'failed' || response.error == null);
  check(status === 'incomplete' || details == null);
  const terminal = status === 'completed' || status === 'incomplete';
  check(!terminal || (Array.isArray(response.output) && object(usage)));
  let text = '', refused = false, unfinished = false;
  for (const item of response.output ?? []) {
    check(object(item));
    if (item.type === 'reasoning') continue;
    check(item.type === 'message' && item.role === 'assistant' && Array.isArray(item.content));
    if (item.status != null && item.status !== 'completed') unfinished = true;
    for (const part of item.content) {
      check(object(part));
      if (part.type === 'refusal') {
        check(typeof part.refusal === 'string');
        refused = true;
      } else {
        check(part.type === 'output_text');
        text += clean(part.text, 100000);
      }
    }
  }
  clean(text, 100000);
  let totals = null;
  if (usage != null) {
    const { input_tokens: i, output_tokens: o, total_tokens: t } = usage;
    const cached = usage.input_tokens_details?.cached_tokens ?? null;
    const reasoning = usage.output_tokens_details?.reasoning_tokens ?? null;
    check(count(i) && i > 0 && count(o) && o <= body.max_output_tokens && count(i + o) &&
      (t == null || t === i + o) && (cached === null || (count(cached) && cached <= i)) &&
      (reasoning === null || (count(reasoning) && reasoning <= o)));
    totals = { input_tokens: i, output_tokens: o, total_tokens: i + o,
      cached_tokens: cached, reasoning_tokens: reasoning };
  }
  const completed = status === 'completed' && !unfinished && !refused && !!text.trim();
  const finish_reason = refused ? 'refusal' : completed ? 'stop'
    : status === 'incomplete' && details?.reason === 'max_output_tokens' ? 'length'
    : status === 'incomplete' && details?.reason === 'content_filter' ? 'content_filter'
    : status !== 'completed' ? status : unfinished ? 'incomplete' : 'empty';
  return { model: body.model, status, text, completed, refused, finish_reason, usage: totals };
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  try {
    const command = process.argv[2];
    check(process.argv.length === 3 && ['request', 'parse'].includes(command));
    const transform = command === 'request' ? buildRequest : parseResponse;
    const chunks = [];
    for await (const chunk of process.stdin) chunks.push(chunk);
    const input = JSON.parse(new TextDecoder('utf8', { fatal: true }).decode(Buffer.concat(chunks)));
    console.log(JSON.stringify(Array.isArray(input) ? input.map(transform) : transform(input)));
  } catch {
    console.error('Trace rejected the request or response schema.');
    process.exitCode = 1;
  }
}
