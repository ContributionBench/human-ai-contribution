// A local adaptive character model. Each call owns its counts and reads only
// the supplied strings. No trained weights, network requests or text storage.
(() => {
  "use strict";

  const MAX_CHARS = 20000;
  const MAX_PASSAGES = 64;
  const MIN_SOURCE_ORDER = 2;
  const ORDER = 5;
  const PRIOR_MASS = 4;
  const UNIFORM = 1 / (0x110000 - 0x800); // Exclude surrogate code points.
  const EPSILON = 1e-8;
  // Match the whitespace recognized by the Python passage splitter.
  const NONBLANK = /[^\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]/u;
  // Keep these English period heuristics in sync with pair.py.
  const PREFIXES = new Set("mr mrs ms dr prof rev st e.g i.e vs cf fig figs eq".split(" "));
  const ABBREVIATIONS = new Set("etc jr sr inc ltd co a.m p.m approx".split(" "));
  const NUMBER_PREFIXES = new Set(
    "no nos p pp vol jan feb mar apr jun jul aug sep sept oct nov dec".split(" ")
  );
  const INITIALS = /^(?:[A-Z]\.)*[A-Z]$/u;
  const SENTENCE_START = /^(?:["'“‘「『]|(?:A|An|The|This|That|These|Those|I|It|He|She|We|They|You|But|And|Then|Next|However)\b(?!\.))/u;

  function check(value, name) {
    if (typeof value !== "string") throw new TypeError(name + " must be a string.");
    let length = 0;
    for (const symbol of value) {
      if (++length > MAX_CHARS) throw new RangeError(name + " exceeds 20,000 Unicode code points.");
      const point = symbol.codePointAt(0);
      if (!point) throw new RangeError(name + " contains a NUL byte.");
      if (point >= 0xd800 && point <= 0xdfff) throw new RangeError(name + " contains invalid Unicode.");
    }
    if (name === "baseline" && !length) return;
    if (length <= MIN_SOURCE_ORDER) {
      throw new RangeError("The character estimate needs at least 3 characters in the " +
        name + ". Use a local GGUF model for shorter text.");
    }
    if (!NONBLANK.test(value)) {
      throw new RangeError(name + " must contain nonblank text.");
    }
  }

  function internalPeriod(output, match, end, legacy) {
    if (match[0] === ".") return true; // Decimals, domains and other unspaced text.
    if (/[\r\n\v\f\x85\u2028\u2029]/u.test(match[0])) return false;
    let start = match.index;
    while (start && /[\w.]/u.test(output[start - 1])) start--;
    const word = output.slice(start, match.index);
    // Keep line-leading ordered list markers with their text, as in pair.py.
    if (!legacy && /^[0-9]{1,9}$/u.test(word)) {
      while (start && !NONBLANK.test(output[start - 1])) {
        if (/[\r\n\v\f\x85\u2028\u2029]/u.test(output[start - 1])) return true;
        start--;
      }
      if (!start) return true;
    }
    const lower = word.toLowerCase();
    if (PREFIXES.has(lower)) return true;
    if (ABBREVIATIONS.has(lower)) return /[a-z0-9]/u.test(output[end]);
    if (INITIALS.test(word)) return !SENTENCE_START.test(output.slice(end));
    return NUMBER_PREFIXES.has(lower) && /[0-9]/u.test(output[end]);
  }

  function split(output, legacy = false) {
    const boundary = /([.!?。！？…]+["')\]}\u2019\u201d」』】》）]*|[\r\n\v\f\x85\u2028\u2029])[\t-\r\x1c-\x20\x85\xa0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]*/gu;
    const cuts = [0];
    for (const match of output.matchAll(boundary)) {
      const end = match.index + match[0].length;
      if (match[1] === "." && end < output.length && internalPeriod(output, match, end, legacy)) continue;
      if (NONBLANK.test(output.slice(cuts[cuts.length - 1], end))) cuts.push(end);
    }
    if (cuts[cuts.length - 1] < output.length) cuts.push(output.length);
    const n = cuts.length - 1;
    const count = Math.min(n, MAX_PASSAGES);
    const cut = i => cuts[Math.floor(i * n / count)];
    return Array.from({length: count}, (_, i) => output.slice(cut(i), cut(i + 1)));
  }

  function estimateInfluence(prompt, output, baseline = "") {
    check(prompt, "prompt");
    check(output, "output");
    check(baseline, "baseline");

    // For each retained context h and next character x, record(h).used
    // counts all continuations and record(h+x).seen counts continuations x.
    const counts = new Map();
    function record(key) {
      let row = counts.get(key);
      if (!row) {
        row = {seenB: 0, seenC: 0, usedB: 0, usedC: 0};
        counts.set(key, row);
      }
      return row;
    }

    function read(parts, learnB, learnC) {
      const scoring = learnB && learnC;
      const history = [];
      const passages = [];
      for (const text of parts) {
        let b = 0, c = 0;
        for (const symbol of text) {
          let pb = UNIFORM, pc = UNIFORM;
          let context = "";
          for (let order = 0; order <= history.length; order++) {
            if (order) context = history[history.length - order] + context;
            // Single characters and pairs come only from past output.
            // The two source texts supply transitions after 2 to 5 characters.
            if (!scoring && order < MIN_SOURCE_ORDER) continue;
            const prev = record(context);
            const next = record(context + symbol);
            if (scoring) {
              // Start with unigram counts, then interpolate longer contexts.
              if (prev.usedB) pb = (next.seenB + PRIOR_MASS * pb) / (prev.usedB + PRIOR_MASS);
              if (prev.usedC) pc = (next.seenC + PRIOR_MASS * pc) / (prev.usedC + PRIOR_MASS);
            }
            // Each order reads only its own counts, before adding this symbol.
            if (learnB) { prev.usedB++; next.seenB++; }
            if (learnC) { prev.usedC++; next.seenC++; }
          }
          if (scoring) {
            b -= Math.log(pb);
            c -= Math.log(pc);
          }
          history.push(symbol);
          if (history.length > ORDER) history.shift();
        }
        if (scoring) {
          passages.push({
            text,
            baseline_nats: b,
            prompt_nats: c,
            score: b > EPSILON ? (b - c) / b : null
          });
        }
      }
      return passages;
    }

    // A fresh history at each source boundary prevents cross-text n-grams.
    // All output passages share one continuous left-to-right history.
    read([baseline], true, false);
    read([prompt], false, true);
    const passages = read(split(output), true, true);
    const b = passages.reduce((sum, p) => sum + p.baseline_nats, 0);
    const c = passages.reduce((sum, p) => sum + p.prompt_nats, 0);
    if (!(b > EPSILON) || !Number.isFinite(b) || !Number.isFinite(c)) {
      throw new RangeError("The output loss is unavailable or too small for a stable ratio.");
    }
    for (const p of passages) p.impact = (p.baseline_nats - p.prompt_nats) / b;
    return {score: (b - c) / b, baseline_nats: b, prompt_nats: c, passages};
  }

  globalThis.estimateInfluence = estimateInfluence;
})();
