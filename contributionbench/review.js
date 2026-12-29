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

  // Match Python str.strip(), including its treatment of control characters and BOM.
  function strip(text) {
    let i = 0, j = text.length;
    while (i < j && !NONBLANK.test(text[i])) i++;
    while (j > i && !NONBLANK.test(text[j-1])) j--;
    return text.slice(i, j);
  }

  // Use the same parser to diagnose a paste and to score it. As in ideas._decode,
  // a malformed line invalidates the batch. A bad vote invalidates just its ID.
  function parse(reply, index, plan) {
    const codes = protocol.codes[index];
    const reject = message => ({rows:new Map(), message});
    const rows = new Map();
    if (typeof reply !== "string" || !NONBLANK.test(reply) || [...reply].length > MAX_CHARS)
      return reject("Paste the model's reply, up to 20,000 characters.");
    let message = "";
    const lines = reply.split(/\r\n|[\r\n\v\f\x1c-\x1e\x85\u2028\u2029]/u);
    for (const [i, raw] of lines.entries()) {
      const line = strip(raw);
      if (!line) continue;
      const match = /^([1-9][0-9]?)\s+([A-Z])\s+(-|[1-9][0-9]?(?:,[1-9][0-9]?)*)$/u.exec(line);
      if (!match || line.includes("\ufeff"))
        return reject("Line " + (i+1) + " has unexpected formatting. Paste only the numbered rows without explanations or code fences.");
      const id = +match[1];
      if (id > plan.claims.length)
        return reject("Line " + (i+1) + " has an unexpected item number. Check that the reply belongs to this request.");
      const status = codes[match[2]];
      const sources = match[3] === "-" ? [] : match[3].split(",").map(Number).sort((a,b) => a-b);
      const cite = status === "supported" || status === "contradicted";
      let issue = "";
      if (rows.has(id)) issue = "appears more than once.";
      else if (!status) issue = "has an unexpected code. Check that you copied the reply from chat " + (index+1) + ".";
      else if (cite && !sources.length) issue = "requires a citation.";
      else if (!cite && sources.length) issue = "requires a dash in place of citations.";
      else if (new Set(sources).size !== sources.length) issue = "cites a passage more than once.";
      else if (sources.some(v => v > plan.sources.length)) issue = "cites a passage that does not exist.";
      rows.set(id, issue ? null : {status, sources});
      if (issue && !message) message = "Item " + id + " " + issue;
    }
    const missing = plan.claims.filter(c => !rows.has(c.id)).map(c => c.id);
    if (missing.length && !message) message = "Missing " + (missing.length === 1 ? "item " : "items ") + missing.join(", ") + ". Paste the complete reply.";
    return {rows, message};
  }

  function reviewManual(plan, first, second) {
    const votes = [first, second].map((text,i) => parse(text, i, plan).rows);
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
  globalThis.reviewPassages = split;
  globalThis.stripReviewText = strip;
  globalThis.inspectReply = (plan, index, text) => {
    const {rows, message} = parse(text, index, plan);
    return {message, valid:[...rows.values()].filter(Boolean).length};
  };

  globalThis.planChecklist = function (draft, text) {
    if (typeof text !== "string" || [...text].length > 20000 || /[\0\ud800-\udfff]/u.test(text))
      throw Error("Use up to 20,000 characters of valid text for your checklist.");
    const ideas = text.split(/\r\n|[\r\n\u2028\u2029]/u).map(strip).filter(Boolean);
    if (ideas.length < 1 || ideas.length > 8)
      throw Error("Provide one to eight ideas, one per line.");
    if (new Set(ideas).size !== ideas.length)
      throw Error("Remove repeated ideas from the checklist.");
    checkText(draft, "the draft");
    const sources = split(draft).map((text, i) => ({id:i+1, text}));
    const claims = ideas.map((text, i) => ({id:i+1, text}));
    return assemble(sources, claims);
  };
  globalThis.checklistPairs = function (ideas) {
    const invalid_pairs = ideas.filter(item => item.reason === "invalid_review").length;
    const valid_pairs = ideas.length - invalid_pairs;
    const review_status = !invalid_pairs ? "complete" : valid_pairs ? "partial" : "no_valid_pairs";
    return {valid_pairs, invalid_pairs, review_status};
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
    const pairs = checklistPairs(ideas);
    return {ideas, passages:report.sources, counts, weighted_shares, requests:2, ...pairs,
      supported_share:pairs.valid_pairs ? weighted_shares.kept : null,
      sensitivity:[weighted_shares.kept, (counts.kept + counts.uncertain) / ideas.length]};
  };
})();
