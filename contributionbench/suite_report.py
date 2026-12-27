"""Shareable summaries of a frozen choice. Input text stays private."""


def _pairs(result):
    n = len(result["fields"])
    return sum(c["mask"].count("0") == 2 for c in result["candidates"]), n * (
        n - 1
    ) // 2


def markdown(result):
    v = result["verify"]
    dev = result["dev"]
    s = result["status"].upper()
    delta = result["full_cost"] - result["selected_cost"]

    def names(group):
        return ", ".join(f"`{i}`" for i in group) or "none"

    unit = "characters" if "locked" in result else "cost units"
    source = {
        "replay": "Recorded scores",
        "api": "API run",
        "callback": "Local grading",
    }.get(result.get("source"), "Local grading")
    tested_pairs, all_pairs = _pairs(result)
    lines = [
        f"## ContributionBench · {s}",
        "",
        f"{source} · Model `{result.get('model', 'custom')}` · {result['tested']} subsets · {result['evaluations']} evaluations",
        "",
        f"Proposed removal: {names(result['drop'])}  ",
        f"Locked: {names(result.get('locked', []))}  ",
        f"Template: {result['full_cost']} → {result['selected_cost']} {unit} ({delta} fewer)",
        "",
        f"Minimum score {result['min_score']:.2%} · At least one passing check per split · Allowed drop {100 * result['max_drop']:.2f} pp",
        "",
        "| Split | Cases | Original | Candidate | Change |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for label, d in [("Development", dev), ("Verification", v)]:
        lines.append(
            f"| {label} | {d['case_count']} | {d['full_passed']}/{d['total']} ({d['full_score']:.2%}) | {d['passed']}/{d['total']} ({d['score']:.2%}) | {100 * d['delta']:+.2f} pp |"
        )
    if not result["complete"]:
        lines += [
            "",
            f"Partial search. Tested {tested_pairs}/{all_pairs} possible two-block removals.",
        ]
    for label, d in [("Development", dev), ("Verification", v)]:
        if not d["meets_floor"]:
            reason = (
                "no checks passed"
                if not d["passed"]
                else "score below the required minimum"
            )
            lines += [
                "",
                f"**{label} failed** ({reason}). Review the task and grading rules.",
            ]
        if d["zero_checks"]:
            lines += [
                "",
                f"{label} checks that never passed for the selection: {names(d['zero_checks'][:15])}",
            ]
        if d["persistent_protected"]:
            lines += [
                "",
                f"{label} protected checks wrong in both versions: {d['persistent_protected']}",
            ]
    lines += [
        "",
        f"New protected failures: {len(v['protected_failures'])}  ",
        f"Lower-scoring cases: {names(v['regressed'][:15])}  ",
        f"Unstable cases: {len(v['unstable'])}",
    ]
    if len(v["regressed"]) > 15:
        lines.append(
            f"Showing the first 15 of {len(v['regressed'])} lower-scoring cases."
        )
    if v["unstable"]:
        lines += [
            "",
            "Repeated scores varied. Matching by repeat number can flag a loss even when both versions have the same pass rate.",
        ]
    if v["ci95"] is not None and v["ci95"][0] == v["ci95"][1]:
        lines += [
            "",
            "The case bootstrap has no spread at the reported percentiles. It cannot establish the risk on new cases.",
        ]
    elif v["ci95"] is not None:
        low, high = v["ci95"]
        lines += [
            "",
            f"Paired 95% case bootstrap: {low * 100:+.2f} to {high * 100:+.2f} pp. Conditional on the recorded runs.",
        ]
    if v["protected_failures"]:
        lines += ["", "### Newly failed protected checks", ""]
        for row in v["protected_failures"][:15]:
            lines.append(
                f"- `{row['case']}` / `{row['check']}`, repeat {row['repeat']}"
            )
        if len(v["protected_failures"]) > 15:
            lines.append("- Additional failures in the full report.")
    if result["interactions"]:
        lines += ["", "### Failed combinations of individually eligible cuts", ""]
        lines.extend("- " + names(c["drop"]) for c in result["interactions"][:10])
    lines += [
        "",
        {
            "rejected": "No version cleared the quality gate. Review the original and the tests."
            if result["mask"] == "1" * len(result["fields"])
            else "Keep the original. A new proposal needs fresh verification cases.",
            "verified": "The frozen candidate met the configured checks on this suite.",
            "unchanged": "The original was selected. No reduction was verified.",
        }[result["status"]],
    ]
    return "\n".join(lines) + "\n"


def _public_data(result):
    """Project scores and IDs only, even if a caller adds raw text to the result."""

    def pick(row, keys):
        return {k: row[k] for k in keys.split()}

    def events(rows, keys):
        return [pick(row, keys) for row in rows]

    def exact_cost(value):
        # JavaScript numbers cannot represent every allowed Python cost.
        return str(value) if value >= 2**53 else value

    def candidate(row):
        out = pick(row, "mask drop score delta eligible regressed unstable")
        out["cost"] = exact_cost(row["cost"])
        out["protected_failures"] = events(
            row["protected_failures"], "case check repeat"
        )
        return out

    def split(row):
        out = pick(
            row,
            "full_score score delta case_count ci95 passed full_passed total persistent_protected zero_checks meets_floor",
        )
        out["failures"] = len(row["protected_failures"])
        out["cases"] = []
        for case in row["cases"]:
            one = pick(case, "id full_score score delta unstable protected")
            for kind in ("lost", "gained"):
                one[kind] = events(case[kind], "check repeat")
            out["cases"].append(one)
        return out

    data = pick(
        result,
        "status fields mask keep drop repeats max_drop min_score tested complete evaluations",
    )
    data.update(
        full_cost=exact_cost(result["full_cost"]),
        selected_cost=exact_cost(result["selected_cost"]),
        model=result.get("model", "custom"),
        locked=result.get("locked", []),
        unit="characters" if "locked" in result else "cost units",
        fingerprint=result.get("fingerprint"),
        source=result.get("source", "callback"),
        pairs=_pairs(result),
        dev=split(result["dev"]),
        verify=split(result["verify"]),
        candidates=[candidate(row) for row in result["candidates"]],
        interactions=[row["mask"] for row in result["interactions"]],
    )
    if "usage" in result:
        data["usage"] = pick(
            result["usage"], "input_tokens output_tokens estimated_usd"
        )
    return data


def render_suite(result: dict) -> str:
    """A standalone, local report with inert JSON and text-only DOM updates."""
    import json

    raw = json.dumps(
        _public_data(result), ensure_ascii=True, allow_nan=False, separators=(",", ":")
    )
    raw = raw.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _PAGE + raw + _SCRIPT


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; form-action 'none'; base-uri 'none'; img-src data:">
<meta name="referrer" content="no-referrer">
<link rel="icon" href="data:,">
<title>ContributionBench | Prompt optimization report</title>
<style>
:root {--ink:#153638;--muted:#476267;--teal:#00695e;--line:#d5e2e1;--mist:#eef6f4;--warn:#993816}
* {box-sizing:border-box}
body {margin:0;background:#f4f8f7;color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif;
  font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
main {max-width:1130px;margin:auto;padding:22px 34px 34px}
header,.brand,.between,.controls,.pages,.tabs {display:flex;align-items:center;gap:10px;flex-wrap:wrap}
header,.between,.pages {justify-content:space-between}
header {margin-bottom:22px}
.brand {font-size:19px;font-weight:750;letter-spacing:-.5px}
.mark {display:flex;align-items:flex-end;gap:3px;height:21px}
.mark i {width:5px;height:100%;background:var(--teal)}
.mark i:first-child {height:55%}
.mark i:last-child {height:76%;background:#da7543}
h1,h2,h3,p,dl,dd {margin:0}
h1 {font-size:clamp(26px,3vw,36px);line-height:1.14;letter-spacing:-.035em;margin:12px 0 8px}
h2 {font-size:21px;letter-spacing:-.025em}
h3 {font-size:17px}
small,.meta,footer {font-size:13px;color:var(--muted)}
p {color:var(--muted);font-size:14px}
section {background:white;border:1px solid var(--line);border-radius:13px;padding:21px 24px;margin-bottom:18px}
.hero {background:#123f42;color:white;padding:24px 26px;display:grid;grid-template-columns:1.55fr 1fr;gap:22px 34px;align-items:center}
.hero p,.hero dt {color:#cde5e3}
#status {font-size:12px;letter-spacing:.09em;text-transform:uppercase;font-weight:750;padding:5px 9px;border-radius:5px;background:#c0f3de;color:#104b42}
#status.rejected {color:#762e12;background:#ffdbc4}
#status.unchanged {color:#254348;background:#dcedef}
.lengths {font-size:14px}
.lengths b {font-weight:600}
.track {height:10px;border-radius:3px;background:#335e60;margin:6px 0 12px}
.track i {height:100%;display:block;border-radius:3px;background:#a3c3c4}
#short {background:#6fdfb9}
.blocks {grid-column:1/-1;display:grid;grid-template-columns:repeat(3,minmax(0,1fr));border-top:1px solid #41676a;padding-top:14px;gap:16px}
dt {font-size:13px;color:var(--muted);font-weight:600}
dd {margin-top:3px}
.compare {display:grid;grid-template-columns:1fr 1fr;gap:18px;margin:12px 0}
.split {padding:14px 16px;background:#f4f7f7;border-radius:9px}
#verify {background:var(--mist)}
.split dl {display:flex;align-items:start;gap:12px 24px;flex-wrap:wrap;margin:12px 0 10px}
.split dd {font-size:22px;line-height:1.2;font-weight:650;letter-spacing:-.025em}
.split p {font-size:13px}
.negative {color:var(--warn)}
.positive {color:var(--teal)}
button,input,select {font:inherit;color:var(--ink);font-size:14px;min-height:38px;padding:7px 12px;max-width:100%;background:white;
  border:1px solid #9ab4b1;border-radius:7px}
button {cursor:pointer;font-weight:600;color:var(--teal)}
button:hover:enabled {background:var(--mist)}
button:disabled {color:#637774;opacity:.75;cursor:default}
:focus-visible {outline:3px solid #216eae;outline-offset:2px}
.tabs {gap:6px}
.tabs button[aria-pressed=true] {background:var(--teal);color:white;border-color:var(--teal)}
.controls {margin:14px 0;align-items:end}
.controls label {display:flex;flex-direction:column;gap:4px;font-size:13px;color:var(--muted);font-weight:600}
.controls .search {flex:1;min-width:12rem}
.controls input,.controls select {font-weight:400;width:100%}
#guide {margin-top:10px}
table {border-spacing:0;width:100%;font-size:14px;text-align:right;table-layout:fixed}
th,td {border-bottom:1px solid var(--line);padding:11px 10px}
thead th {background:#f1f5f5;color:var(--muted);font-size:13px}
th:first-child {text-align:left;width:26%}
th:last-child {width:27%}
tbody th {padding:4px 8px}
tbody button {border:none;background:none;padding:5px 2px;text-align:left;text-decoration:underline;text-underline-offset:3px}
tbody button::before {content:"+";display:inline-block;width:18px;text-decoration:none}
tbody button[aria-expanded=true]::before {content:"−"}
tbody button[aria-expanded=true],tr.open {background:#e6f5ef}
tbody small {display:block;font-weight:500;margin:0 0 5px 21px}
.detail td {padding:13px 18px;text-align:left;background:#f6faf9}
.detail dl {display:grid;grid-template-columns:minmax(100px,150px) 1fr;gap:6px 12px;max-height:24rem;overflow:auto}
.detail dd {margin:0}
.pages {font-size:13px;margin-top:14px;color:var(--muted)}
#empty {padding:20px 0}
footer {display:grid;gap:5px}
[hidden] {display:none!important}
@media(max-width:850px) {
  main {padding:18px}
  .hero {grid-template-columns:1fr}
  .compare {grid-template-columns:1fr;gap:10px}
  .lengths {max-width:100%}
  section {padding:18px}
}
@media(max-width:620px) {
  main {padding:14px 10px}
  header {margin:0 4px 16px}
  section,.hero {padding:16px 13px}
  .blocks {grid-template-columns:1fr;gap:7px}
  .blocks div {display:grid;grid-template-columns:108px 1fr;align-items:baseline}
  .split {padding:12px}
  .split dd {font-size:18px}
  .split dl {gap:8px 14px}
  .controls label {width:100%}
  .controls input,.controls select {font-size:16px}
  .tabs {width:100%}
  .tabs button {flex:1;padding:8px 4px}
  thead {position:absolute;clip-path:inset(50%);height:1px;width:1px;overflow:hidden}
  table,tbody {display:block}
  tbody tr {display:grid;grid-template-columns:1fr 1fr;gap:3px 6px;padding:8px;border-bottom:1px solid var(--line)}
  tbody td,tbody th,tbody th:first-child {border:none;padding:2px;text-align:left;width:100%}
  tbody small {margin:0 0 2px 20px}
  tbody th,.detail td {grid-column:1/-1}
  td[data-name]::before {content:attr(data-name);display:block;color:var(--muted);font-size:12px}
  .detail {background:#f6faf9}
  .detail td {padding:5px}
  .detail dl {grid-template-columns:1fr;gap:1px}
  .detail dd {margin-bottom:6px}
}
@media print {
  main {padding:0}
  .tabs,.controls,.pages button {display:none}
  section,tr {break-inside:avoid}
  .hero {print-color-adjust:exact;-webkit-print-color-adjust:exact}
  .detail dl {max-height:none;overflow:visible}
}
</style>
</head>
<body>
<main>
<header>
  <div class="brand"><span class="mark" aria-hidden="true"><i></i><i></i><i></i></span>ContributionBench</div>
  <div class="meta" id="model"></div>
</header>
<noscript>Enable JavaScript to explore the results stored in this file.</noscript>
<section class="hero" aria-labelledby="title">
  <div><span id="status"></span><h1 id="title"></h1><p id="reason"></p></div>
  <div class="lengths">
    <div class="between">Original <b id="before"></b></div>
    <div class="track" aria-hidden="true"><i id="long"></i></div>
    <div class="between">Proposed <b id="after"></b></div>
    <div class="track" aria-hidden="true"><i id="short"></i></div>
    <p id="reduction"></p>
  </div>
  <dl class="blocks">
    <div><dt>Proposed cuts</dt><dd id="drop"></dd></div>
    <div><dt>Retained</dt><dd id="keep"></dd></div>
    <div><dt>Locked</dt><dd id="locked"></dd></div>
  </dl>
</section>
<section aria-labelledby="performance">
  <div class="between"><h2 id="performance">Check pass rates</h2><span class="meta" id="tolerance"></span></div>
  <div class="compare">
    <div id="dev" class="split"></div>
    <div id="verify" class="split"></div>
  </div>
  <p id="limits"></p>
</section>
<section aria-labelledby="explore">
  <div class="between">
    <h2 id="explore">Inspect results</h2>
    <div class="tabs" role="group" aria-label="Result view">
      <button id="cases" aria-pressed="true">Case results</button>
      <button id="variants" aria-pressed="false">Tested variants</button>
    </div>
  </div>
  <p id="guide"></p>
  <div class="controls">
    <label id="splitLabel">Dataset<select id="split"><option value="verify">Verification</option><option value="dev">Development</option></select></label>
    <label>Show<select id="filter"></select></label>
    <label class="search">Search<input type="search" id="search" autocomplete="off"></label>
    <button id="clear">Reset</button>
  </div>
  <table aria-label="Recorded results" id="results"><thead><tr id="columns"></tr></thead><tbody id="rows"></tbody></table>
  <p hidden id="empty">No matches. Try another search or reset the filters.</p>
  <div class="pages">
    <span id="count" role="status"></span>
    <div><button id="prev">Previous</button> <button id="next">Next</button></div>
  </div>
</section>
<footer>
  <span id="design"></span>
  <span id="usage" hidden></span>
  <span id="fingerprint" hidden></span>
  <span>Offline report. Review case, block and check IDs before sharing.</span>
</footer>
</main>
<script id="data" type="application/json">"""


_SCRIPT = r"""</script>
<script>
"use strict";
(() => {
const $ = id => document.getElementById(id);
const data = JSON.parse($("data").textContent);
const put = (id, text) => { $(id).textContent = text; };
function append(parent, tag, text, cls) {
  const el = document.createElement(tag);
  if (text !== undefined) el.textContent = text;
  if (cls) el.className = cls;
  parent.append(el);
  return el;
}
const count = n => n.toLocaleString("en-US");
const pct = x => (100*x).toFixed(2) + "%";
const pp = x => (x < 0 ? "−" : x > 0 ? "+" : "") + Math.abs(100*x).toFixed(2) + " pp";
const sign = x => x < 0 ? "negative" : x > 0 ? "positive" : "";
const names = xs => xs.join(", ") || "None";
const amount = x => count(BigInt(x));
const frozen = data.mask;
const full = "1".repeat(data.fields.length);
const same = frozen === full;
const issues = new Set(data.interactions);
const dev = data.dev, verify = data.verify;
const n = BigInt(data.full_cost), m = BigInt(data.selected_cost);
const scale = Number(n || 1n);
const source = {replay: "Recorded scores", api: "API run", callback: "Local grading"};
put("model", data.model + "  ·  " + source[data.source] + "  ·  " + count(data.evaluations) + " evaluations");
put("status", data.status);
if (data.status === "rejected") {
  $("status").className = "rejected";
  put("title", same ? "No version cleared the quality gate." : "Keep the original prompt.");
  const failure = !dev.meets_floor ? dev : !verify.meets_floor ? verify : null;
  const stage = failure === dev ? "development" : "verification";
  put("reason", (failure ? (failure.passed ? "The score fell below the required minimum on " + stage + "." :
    "No checks passed on " + stage + ". Review the answer format and grader.") : verify.failures ? "A protected check failed after the cut." :
    "The held-out score fell beyond the allowed drop.") + " Test any revised proposal on fresh cases.");
} else if (same) {
  $("status").className = "unchanged";
  put("title", "The original prompt was selected.");
  put("reason", "No proposed change beat the original under the development rules. Only the original ran on verification cases.");
} else {
  put("title", "The proposal passed verification.");
  put("reason", "The frozen choice met the score and protection rules on these held-out cases. Results may differ on new inputs.");
}
put("before", amount(n) + " " + data.unit);
put("after", amount(m) + " " + data.unit);
$("long").style.width = n ? "100%" : "0%";
$("short").style.width = Number(m) * 100 / scale + "%";
put("reduction", n === m ? "No change in cost" :
  amount(n-m) + " fewer " + data.unit + " (" + pct(Number(n-m) / scale) + " reduction)");
for (const key of ["drop", "keep", "locked"]) put(key, names(data[key]));
put("tolerance", "Minimum " + pct(data.min_score) + " and at least one pass per split  ·  Allowed drop " + pp(data.max_drop).replace("+", "") + "  ·  New protected failures allowed 0");
function chart(key, label, d) {
  const root = $(key), top = append(root, "div", undefined, "between");
  append(top, "h3", label);
  append(top, "small", count(d.case_count) + (d.case_count === 1 ? " case" : " cases"));
  const list = append(root, "dl");
  for (const [name,value,cls] of [["Original",pct(d.full_score)],["Proposed",pct(d.score)],["Change",pp(d.delta),sign(d.delta)]]) {
    const pair = append(list, "div");
    append(pair, "dt", name);
    append(pair, "dd", value, cls);
  }
  const losses = d.cases.reduce((sum, c) => sum + c.lost.length, 0);
  append(root, "p", "New failures " + count(losses) + "  ·  Protected " + count(d.failures), d.failures ? "negative" : "");
  append(root, "p", "Checks passed " + count(d.full_passed) + "/" + count(d.total) + " → " + count(d.passed) + "/" + count(d.total));
  if (d.persistent_protected) append(root,"p","Protected checks wrong in both versions " + count(d.persistent_protected),"negative");
  if (d.zero_checks.length) append(root,"p","Never passed for the selected prompt: " + names(d.zero_checks),"negative");
  append(root, "p", d.ci95 && d.ci95[0] === d.ci95[1] ? "No spread at the bootstrap percentiles. Risk on new cases remains unknown." : d.ci95 ? "95% interval from " + d.ci95.map(pp).join(" to ") : "One case. No interval available.");
}
chart("dev","Development",dev);
chart("verify","Held-out verification",verify);
put("limits","Changes are in percentage points (pp). New failures count checks that passed before and failed in the same repeat. Independent runs can vary by chance. Intervals resample whole cases and hold recorded runs fixed. Development scores reflect selection.");
put("design", count(data.tested) + (data.complete ? " variants (all subsets)" : " variants (partial search, " + data.pairs.join("/") + " two-block removals)") +
    "  ·  " + count(data.repeats) + (data.repeats === 1 ? " run" : " repeats") +
    " per tested variant and case  ·  Frozen mask " + frozen + "  ·  Bit order " + names(data.fields));
if (data.usage) {
  const u = data.usage;
  $("usage").hidden = false;
  put("usage", count(u.input_tokens) + " input tokens  ·  " + count(u.output_tokens) +
      " output tokens  ·  Estimated cost $" + u.estimated_usd.toFixed(6));
}
if (data.fingerprint) {
  $("fingerprint").hidden = false;
  put("fingerprint", "Suite fingerprint " + data.fingerprint);
}
for (const split of [dev,verify]) {
  for (const c of split.cases) {
    const keys = new Set(c.protected);
    c.failures = c.lost.filter(e => keys.has(e.check)).length;
  }
  split.cases.sort((a,b) => b.failures-a.failures || b.lost.length-a.lost.length || a.delta-b.delta);
}
data.candidates.sort((a,b) => Number(b.mask === frozen)-Number(a.mask === frozen)
  || Number(b.eligible)-Number(a.eligible) || Number(BigInt(a.cost)-BigInt(b.cost)));
const caseFilters = [
  ["all","All cases", () => true],
  ["protected","New protected failures", c => c.failures],
  ["loss","Any new failure", c => c.lost.length],
  ["regressed","Lower score", c => c.delta < 0],
  ["gain","Newly passed checks", c => c.gained.length],
  ["unstable","Varied across repeats", c => c.unstable]
];
const variantFilters = [
  ["all","All variants", () => true],
  ["eligible","Eligible", c => c.eligible],
  ["failed","Ineligible", c => !c.eligible],
  ["protected","New protected failures", c => c.protected_failures.length],
  ["interaction","Failed combinations", c => issues.has(c.mask)]
];
const events = xs => xs.map(e => (e.case ? e.case + " / " : "") + e.check + " (repeat " + e.repeat + ")");
function detail(row, obj) {
  const td = append(row, "td");
  td.colSpan = 5;
  const dl = append(td, "dl");
  dl.tabIndex = 0;
  dl.setAttribute("aria-label", "Details for " + (variant ? obj.mask : obj.id));
  function item(key, value, cls) {
    append(dl,"dt",key);
    append(dl,"dd",value,cls);
  }
  if (variant) {
    item("Proposed cuts",names(obj.drop));
    item("Retained",names(data.fields.filter((_, i) => obj.mask[i] === "1")));
    if (issues.has(obj.mask)) item("Combination", "Each cut passed alone. Together they failed the development rules.", "negative");
    item("Protected failures", names(events(obj.protected_failures)), obj.protected_failures.length ? "negative" : "");
    item("Lower scores",names(obj.regressed));
    item("Variable cases",names(obj.unstable));
    item("Verification",obj.mask === frozen ? pct(verify.score) : obj.mask === full ? pct(verify.full_score) : "Untested");
  } else {
    const protectedKeys = new Set(obj.protected);
    const failed = obj.lost.filter(e => protectedKeys.has(e.check));
    const other = obj.lost.filter(e => !protectedKeys.has(e.check));
    item("Protected failures",names(events(failed)),failed.length ? "negative" : "");
    item("Other new failures",names(events(other)),other.length ? "negative" : "");
    item("New passes",names(events(obj.gained)),obj.gained.length ? "positive" : "");
    item("Protected checks",names(obj.protected));
    item("Repeat variation",data.repeats === 1 ? "Single run" : obj.unstable ? "Results varied" : "No variation observed");
  }
}
let variant = false, offset = 0, matches = [];
const pageSize = 8;
function show(button, obj) {
  const old = $("rows").querySelector("button[aria-expanded=true]");
  if (old) {
    old.setAttribute("aria-expanded","false");
    old.removeAttribute("aria-controls");
    old.closest("tr").classList.remove("open");
    $("detail").remove();
  }
  if (button === old) return;
  const current = button.closest("tr");
  const row = document.createElement("tr");
  row.className = "detail";
  row.id = "detail";
  detail(row,obj);
  current.after(row);
  button.setAttribute("aria-expanded","true");
  button.setAttribute("aria-controls","detail");
  current.classList.add("open");
}
function display() {
  const rows = $("rows"), part = matches.slice(offset,offset+pageSize);
  rows.replaceChildren();
  $("prev").disabled = !offset;
  $("next").disabled = offset + part.length >= matches.length;
  $("empty").hidden = !!part.length;
  put("count",(part.length ? count(offset+1) + " to " + count(offset+part.length) + " of " : "") +
    count(matches.length) + (variant ? (matches.length === 1 ? " variant" : " variants") : (matches.length === 1 ? " case" : " cases")));
  const cols = Array.from($("columns").children, el => el.textContent);
  for (const [i,c] of part.entries()) {
    const row = append(rows,"tr");
    const th = append(row,"th");
    th.scope = "row";
    const button = append(th,"button",variant ? c.mask : c.id);
    button.setAttribute("aria-expanded","false");
    button.addEventListener("click", () => show(button,c));
    if (variant && (c.mask === frozen || c.mask === full))
      append(th,"small", c.mask === full ? (same ? "Original, selected" : "Original") : "Frozen choice");
    if (!variant && c.unstable) append(th,"small","Variable");
    function cell(i, value, cls) {
      const td = append(row,"td",value,cls);
      td.dataset.name = cols[i];
    }
    cell(1,variant ? amount(c.cost) : pct(c.full_score));
    cell(2,pct(c.score));
    cell(3,pp(c.delta),sign(c.delta));
    if (variant) cell(4, c.eligible ? "Eligible" : issues.has(c.mask) ? "Failed combination" : "Ineligible",
        c.eligible ? "positive" : "negative");
    else cell(4, count(c.lost.length) + " lost, " + count(c.gained.length) + " gained" +
        (c.failures ? " (" + count(c.failures) + " protected)" : ""),c.failures ? "negative" : "");
    if (i === 0) show(button,c);
  }
}
function refresh() {
  const query = $("search").value.trim().toLowerCase();
  const test = (variant ? variantFilters : caseFilters)[$("filter").selectedIndex][2];
  const source = variant ? data.candidates : data[$("split").value].cases;
  const hit = str => str.toLowerCase().includes(query);
  matches = source.filter(c => test(c) && (!query || (variant ?
    hit(c.mask) || c.drop.some(hit) || c.protected_failures.some(e => hit(e.check) || hit(e.case)) :
    hit(c.id) || c.protected.some(hit) || c.lost.some(e => hit(e.check)) || c.gained.some(e => hit(e.check)))));
  offset = 0;
  display();
}
function view(useVariants) {
  variant = useVariants;
  $("variants").setAttribute("aria-pressed",String(variant));
  $("cases").setAttribute("aria-pressed",String(!variant));
  $("splitLabel").hidden = variant;
  $("search").value = "";
  $("search").placeholder = variant ? "Mask, cut or failed check" : "Case or check ID";
  put("guide",variant ?
    "Development scores only. Select a mask to inspect cuts. " + count(issues.size) +
    (issues.size === 1 ? " combination" : " combinations") + " failed even though each cut passed alone." :
    "Select a case ID to inspect changed checks and repeat numbers. Protected failures appear first.");
  $("filter").replaceChildren();
  for (const [key,name] of (variant ? variantFilters : caseFilters))
    append($("filter"),"option",name).value = key;
  $("columns").replaceChildren();
  for (const name of (variant ? ["Mask", data.unit === "characters" ? "Characters" : "Cost","Score","Change","Development"] :
      ["Case","Original","Proposed","Change","Checks"]))
    append($("columns"),"th",name).scope = "col";
  refresh();
}
$("cases").onclick = () => view(false);
$("variants").onclick = () => view(true);
$("split").onchange = $("filter").onchange = $("search").oninput = refresh;
$("clear").onclick = () => view(variant);
$("next").onclick = () => { offset += pageSize; display(); };
$("prev").onclick = () => { offset -= pageSize; display(); };
view(false);
})();
</script>
</body>
</html>"""
