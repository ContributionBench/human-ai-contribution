// Prepare the same two messages as plan_ideas. No network or clipboard access here.
(() => {
  "use strict";
  const protocol = //IDEA_PROTOCOL//;
  //PASSAGE_SPLITTER//

  function checkText(text, name) {
    if (typeof text !== "string" || !NONBLANK.test(text)) throw Error("Enter " + name + ".");
    if ([...text].length > MAX_CHARS) throw Error("Shorten " + name + " to 20,000 characters.");
    if (/[\0\ud800-\udfff]/u.test(text)) throw Error("Remove invalid text from " + name + ".");
  }

  function assemble(sources, claims) {
    const data = JSON.stringify({sources, claims});
    return {sources, claims, requests:protocol.guides.map(guide => guide + "\n" + protocol.rules + data)};
  }

  function planManual(prompt, answer) {
    checkText(prompt, "the prompt");
    checkText(answer, "the answer");
    const numbered = text => split(text).map((text, i) => ({id:i+1, text}));
    const sources = numbered(prompt);
    const claims = numbered(answer);
    if (claims.length > 8) throw Error("Use up to eight answer passages at a time or run the CLI for longer texts.");
    return assemble(sources, claims);
  }

  function parse(reply, codes, plan) {
    const rows = new Map();
    if (typeof reply !== "string" || [...reply].length > MAX_CHARS) return rows;
    for (const raw of reply.split(/[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]/u)) {
      const line = raw.trim();
      if (!line) continue;
      const match = /^([1-9][0-9]?)\s+([A-Z])\s+(-|[1-9][0-9]?(?:,[1-9][0-9]?)*)$/u.exec(line);
      if (!match || +match[1] > plan.claims.length) return new Map();
      const id = +match[1];
      const status = codes[match[2]];
      const sources = match[3] === "-" ? [] : match[3].split(",").map(Number).sort((a,b) => a-b);
      const cite = status === "supported" || status === "contradicted";
      const valid = status && !rows.has(id) && cite === Boolean(sources.length)
        && new Set(sources).size === sources.length && sources.every(v => v <= plan.sources.length);
      rows.set(id, valid ? {status, sources} : null);
    }
    return rows;
  }

  function reviewManual(plan, first, second) {
    const votes = [first, second].map((text,i) => parse(text, protocol.codes[i], plan));
    const counts = {supported:0, contradicted:0, untraced:0, unresolved:0};
    const claims = plan.claims.map(c => {
      const reviews = votes.map(map => map.get(c.id) || null);
      const [a,b] = reviews;
      let reason = "agreement";
      if (!a || !b) reason = "invalid_review";
      else if (a.status !== b.status) reason = "status_disagreement";
      else if (a.sources.join() !== b.sources.join()) reason = "source_disagreement";
      else if (a.status === "unresolved") reason = "abstention";
      const status = reason === "agreement" ? a.status : "unresolved";
      counts[status]++;
      return {...c, status, reason, reviews, sources:reason === "agreement" ? a.sources.slice() : []};
    });
    return {sources:plan.sources, claims, counts, requests:2};
  }
  globalThis.planManual = planManual;
  globalThis.reviewManual = reviewManual;

  globalThis.planChecklist = function (draft, text) {
    if (typeof text !== "string" || [...text].length > 20000 || /[\0\ud800-\udfff]/u.test(text))
      throw Error("Use up to 20,000 characters of valid text for your checklist.");
    const ideas = text.split(/\r\n|[\r\n\u2028\u2029]/u).map(s => s.trim()).filter(Boolean);
    if (ideas.length < 1 || ideas.length > 8)
      throw Error("Provide one to eight ideas, one per line.");
    if (new Set(ideas).size !== ideas.length)
      throw Error("Remove repeated ideas from the checklist.");
    checkText(draft, "the draft");
    const sources = split(draft).map((text, i) => ({id:i+1, text}));
    const claims = ideas.map((text, i) => ({id:i+1, text}));
    return assemble(sources, claims);
  };
  globalThis.reviewChecklist = function (plan, first, second) {
    const report = reviewManual(plan, first, second);
    const names = {supported:"kept", contradicted:"reversed", untraced:"untraced", unresolved:"uncertain"};
    const counts = {}, weighted_shares = {};
    for (const [k, status] of Object.entries(names)) {
      counts[status] = report.counts[k];
      weighted_shares[status] = report.counts[k] / report.claims.length;
    }
    const ideas = report.claims.map(c => ({
      id:"idea"+c.id, text:c.text, weight:1, status:names[c.status],
      passages:c.sources, reason:c.reason, reviews:c.reviews
    }));
    return {ideas, passages:report.sources, counts, weighted_shares, requests:2,
      supported_share:weighted_shares.kept,
      sensitivity:[weighted_shares.kept, (counts.kept + counts.uncertain) / ideas.length]};
  };
})();
