"""A self-contained browser view of one ContributionBench result."""

import json


def render_html(result: dict) -> str:
    """Return an offline report. The only variable markup is inert JSON."""
    data = json.dumps(result, ensure_ascii=True, allow_nan=False, separators=(",", ":"))
    # HTML recognizes </script> even inside a JSON string. Keep all data out of
    # the HTML parser, then use textContent for every label in the live view.
    data = data.replace("<", r"\u003c").replace(">", r"\u003e").replace("&", r"\u0026")
    return _PAGE + data + _APP


_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; img-src data:; form-action 'none'; base-uri 'none'">
<meta name="referrer" content="no-referrer">
<link rel="icon" href="data:,">
<title>ContributionBench | Prompt field contributions</title>
<style>
:root {
  --ink:#142f37; --muted:#47616b; --teal:#006e60; --rust:#a3411b;
  --line:#d5dfdf; --paper:#fff; --wash:#f4f7f6; --deep:#113e42;
}
* {box-sizing:border-box}
body {margin:0; background:var(--wash); color:var(--ink); font:16px/1.48
  -apple-system,BlinkMacSystemFont,"Segoe UI",Arial,sans-serif; font-variant-numeric:tabular-nums}
main {max-width:1224px; margin:auto; padding:24px 34px 32px}
header,.between,.legend,.tools,.name,.brand {display:flex; align-items:center; gap:10px; flex-wrap:wrap}
header,.between {justify-content:space-between}
header {padding-bottom:17px; border-bottom:1px solid #b9ccca}
.brand {font-size:18px; font-weight:750; letter-spacing:-.5px}
.mark {display:flex; align-items:flex-end; gap:3px; height:21px}
.mark i {width:5px; background:var(--teal); height:100%}
.mark i:first-child {height:55%}
.mark i:last-child {height:76%; background:#da7543}
h1,h2,p {margin:0}
h1 {font-size:clamp(29px,3vw,40px); margin:24px 0 8px; line-height:1.12; letter-spacing:-.035em}
h2 {font-size:21px; letter-spacing:-.025em; line-height:1.3}
p {color:var(--muted); font-size:14px; margin-top:6px}
#intro {font-size:16px; max-width:850px}
small,.meta,.legend,footer {font-size:13px; color:var(--muted)}
.meta {font-weight:600; overflow-wrap:anywhere}
.scores {display:grid; grid-template-columns:repeat(4,minmax(0,1fr));
  color:white; background:var(--deep); margin:22px 0 18px; padding:22px 0; border-radius:12px}
.scores div {padding:0 24px; border-left:1px solid #406366; min-width:0}
.scores div:first-child {border:none}
.scores span {font-size:14px; font-weight:600}
.scores b {font-size:clamp(25px,2.75vw,37px); display:block; font-weight:600;
  letter-spacing:-.025em; line-height:1.22; margin:4px 0; overflow-wrap:anywhere}
.scores div:first-child b {color:#9df2d5}
.scores small {display:block; color:#c1d9d8}
.grid {display:grid; grid-template-columns:minmax(300px,32%) minmax(0,1fr); gap:18px; align-items:start}
section,details {margin-bottom:18px; border:1px solid var(--line);
  border-radius:12px; background:var(--paper); padding:22px}
button,input,select {font:inherit; accent-color:var(--teal)}
button,select {background:white; border:1px solid #91b2ac; border-radius:6px; color:var(--teal);
  font-weight:600; padding:7px 12px; cursor:pointer; font-size:14px; min-height:36px}
button:hover {background:#ecf7f4}
button:disabled {opacity:.65; cursor:default}
#pages {margin-top:10px}
#pages[hidden] {display:none}
#controls {max-height:34rem; overflow:auto; padding:4px; margin:-4px}
:focus-visible {outline:3px solid #1f7aad; outline-offset:3px}
.unit {border-top:1px solid var(--line); padding:12px 0 11px; margin-top:3px}
.unit:first-child {margin-top:16px}
.name {font-size:15px; font-weight:600; cursor:pointer; line-height:1.4; flex-wrap:nowrap; min-width:0}
.name span,th {overflow-wrap:anywhere}
.name input {margin:0; width:17px; height:17px; flex-shrink:0}
.tools {margin-top:7px; flex-wrap:nowrap; gap:14px}
input[type=number] {font-size:15px; width:84px; padding:6px; background:white; color:var(--ink);
  border:1px solid #afc5c5; border-radius:6px}
input[type=range] {margin:0; min-width:40px; flex:1; cursor:pointer; height:26px}
input:disabled {cursor:default; opacity:.6}
.unit small {white-space:nowrap; margin-left:auto; font-weight:600}
.unit .between {flex-wrap:nowrap}
.unit.off .name {color:var(--muted); font-weight:400}
#status {font-size:13px; border-top:1px solid var(--line); padding-top:13px}
#status.warn {color:var(--rust); font-weight:600}
.scroll {overflow:auto; max-height:30rem; margin-top:14px}
table {font-size:14px; width:100%; border-spacing:0; text-align:right}
td,th {border-bottom:1px solid var(--line); padding:12px 9px}
thead th {position:sticky; z-index:1; top:0; background:var(--wash); color:var(--muted);
  font-size:13px; font-weight:600}
tbody th,th:first-child {text-align:left; padding-left:10px}
tbody th {font-weight:600}
td {white-space:nowrap}
.pos {color:var(--teal)}
.neg {color:var(--rust)}
#ranking {table-layout:fixed}
#ranking th:first-child {width:27%}
#ranking tr>*:nth-child(2) {width:26%; text-align:center}
#ranking td:nth-child(3) {font-weight:700}
#ranking td {white-space:normal; overflow-wrap:anywhere}
.track {height:22px; position:relative; background:linear-gradient(to right,
  transparent calc(50% - .5px),#8ba4a5 calc(50% - .5px),#8ba4a5 calc(50% + .5px),transparent calc(50% + .5px))}
.track i {position:absolute; background:#108577; top:5px; height:12px; border-radius:2px; left:50%}
.track .minus {left:auto; right:50%; background:#c15a2e}
#ranking tr:last-child>* {border-bottom:0}
.caption {margin-top:14px; border-top:1px solid var(--line); padding-top:14px}
.legend {gap:7px}
.key {height:12px; width:100px; border-radius:2px;
  background:linear-gradient(90deg,#a3411b,#f3d4bf,#f4f6f6,#b4e3d9,#006e60)}
#heat {border-spacing:3px}
#heat td,#heat th {min-width:94px; max-width:190px; border:0; padding:10px; text-align:center}
#heat td {font-weight:600; border-radius:3px}
#heat th:first-child {position:sticky; left:0; background:white; text-align:left; min-width:110px}
#heat thead th:first-child {z-index:2}
#heat th span {display:block; font-weight:400; font-size:12px}
#heat th.inactive {color:#53616b; background:#edf0f0}
summary {font-size:16px; font-weight:600; cursor:pointer}
details p {max-width:90ch; margin-top:12px}
footer {display:flex; justify-content:space-between; flex-wrap:wrap; gap:8px}
@media(max-width:950px) {
  main {padding:20px}
  .grid {grid-template-columns:minmax(0,1fr)}
  #controls {display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); column-gap:24px; margin-top:14px}
  .unit:first-child {margin-top:3px}
  .scores div {padding:0 15px}
}
@media(max-width:650px) {
  main {padding:16px 12px}
  .grid {gap:0}
  .scores {grid-template-columns:1fr 1fr; padding:16px 0; gap:16px 0}
  .scores div:nth-child(3) {border:none}
  .scores small,.scores span {font-size:12px}
  #controls {grid-template-columns:minmax(0,1fr); max-height:23rem}
  section,details {padding:16px 12px}
  .unit {padding:9px 0}
  #ranking tr>*:nth-child(2) {display:none}
  #ranking thead th,#ranking td,#ranking tbody th {font-size:12px; padding:10px 3px}
  input[type=number] {font-size:16px}
  h2 {font-size:19px}
  .tools {margin-top:4px}
  .unit .name {font-size:14px}
  #heat th:first-child {min-width:84px}
  #heat td,#heat th {min-width:78px; padding:9px 5px; font-size:13px}
}
@media print {
  * {print-color-adjust:exact; -webkit-print-color-adjust:exact}
  main {padding:0}
  .grid {display:block}
  button,input[type=range] {display:none}
  .scroll,#controls {overflow:visible; max-height:none}
  tr,.scores,.unit {break-inside:avoid}
}
</style>
</head>
<body>
<main>
<header>
  <div class="brand"><span class="mark" aria-hidden="true"><i></i><i></i><i></i></span>ContributionBench</div>
  <div class="meta" id="method"></div>
</header>
<noscript>Enable JavaScript to view this offline report. All values are embedded in the file.</noscript>
<h1>Which prompt fields matter most?</h1>
<p id="intro"></p>
<div class="scores" aria-live="polite" aria-atomic="true">
  <div><span id="metric"></span><b id="current"></b><small id="state"></small></div>
  <div><span>Original gain</span><b id="original"></b><small>Saved priorities</small></div>
  <div><span id="control"></span><b id="pooled"></b><small>All output units</small></div>
  <div><span>Weight coverage</span><b id="coverage"></b><small id="active"></small></div>
</div>
<div class="grid">
<section>
  <div class="between"><h2>Output priorities</h2><button id="reset" type="button">Reset</button></div>
  <p>Adjust a weight or uncheck a unit to see how the ranking changes.</p>
  <div id="controls"></div>
  <p id="status" role="status"></p>
</section>
<div>
<section>
  <div class="between"><h2>Field ranking</h2>
    <select id="order" aria-label="Sort fields by">
      <option value="magnitude">Largest effect</option>
      <option value="signed">Highest gain</option>
    </select>
  </div>
  <p id="rankingNote"></p>
  <div class="scroll" tabindex="0" role="region" aria-label="Ranked field scores">
    <table id="ranking" aria-label="Fields ordered by current weighted contribution">
      <thead><tr><th scope="col">Input field</th><th scope="col">Current effect</th>
        <th scope="col">Current</th><th scope="col">Original</th><th id="controlCol" scope="col"></th>
      </tr></thead>
      <tbody id="ranks"></tbody>
    </table>
  </div>
  <p class="caption" id="explanation"></p>
</section>
<section>
  <div class="between"><h2>Effect by output unit</h2>
    <div class="legend">Negative<span class="key" aria-hidden="true"></span>Positive</div>
  </div>
  <p>Each cell shows one field's effect before weighting. Rows follow the current ranking.</p>
  <div class="between" id="pages" hidden>
    <button type="button" id="previous">Previous</button><small id="range"></small>
    <button type="button" id="next">Next</button>
  </div>
  <div class="scroll" tabindex="0" role="region" aria-label="Field effects across units">
    <table id="heat" aria-label="Unweighted contributions by field and output unit">
      <thead><tr id="units"><th scope="col">Input field</th></tr></thead>
      <tbody id="cells"></tbody>
    </table>
  </div>
  <p id="legend"></p>
</section>
</div>
</div>
<details>
  <summary>Inspect the original measurements and scoring rules</summary>
  <p id="rules"></p>
  <div class="scroll" tabindex="0" role="region" aria-label="Original measurements">
    <table aria-label="Output measurements with all fields hidden and all fields supplied">
      <thead><tr><th scope="col">Output unit</th><th scope="col">Original weight</th>
        <th scope="col">All hidden</th><th scope="col">All supplied</th><th scope="col">Gain</th>
      </tr></thead>
      <tbody id="measurements"></tbody>
    </table>
  </div>
  <p id="support"></p>
</details>
<footer>
  <span>These scores cannot determine a person's share of authorship.</span>
  <span>Offline report · Changes last until reload.</span>
</footer>
</main>
<script type="application/json" id="data">"""

_APP = r"""</script>
<script>
"use strict";
const byId = id => document.getElementById(id);
const data = JSON.parse(byId("data").textContent);
const loss = data.mode === "loss";
const fields = data.attributions;
const control = loss ? "Pooled" : "Uniform";
const show = (id, value) => { byId(id).textContent = value; };
function add(parent, tag, label, css = "") {
  const el = document.createElement(tag);
  if (label != null) el.textContent = label;
  el.className = css;
  parent.appendChild(el);
  return el;
}
function signed(value) {
  if (value == null) return "N/A";
  if (value === 0) return "0.0000";
  const magnitude = Math.abs(value);
  const digits = magnitude < .00005 || magnitude >= 1e4
    ? magnitude.toExponential(2) : magnitude.toFixed(4);
  return (value > 0 ? "+" : "−") + digits;
}
function score(parent, value, colored = false) {
  const tone = value > 0 ? "pos" : value < 0 ? "neg" : "";
  const cell = add(parent, "td", signed(value), colored ? tone : "");
  cell.title = value == null ? "Unavailable" : String(value);
  return cell;
}
const methods = {
  loo: ["Leave-one-out", "Each score measures the change from adding that field last, with every other field supplied. These scores can overlap and need not sum to the gain."],
  exact: ["Exact Shapley", "Each score averages a field's marginal gain across all possible orders of disclosure. The scores sum to the weighted gain before rounding."],
  sample: ["Sampled Shapley", "Each score averages a field's marginal gain over sampled orders of disclosure. Scores can vary by sample, and sum to the weighted gain before rounding."]
};
const [method, description] = methods[data.method];
const metadata = [method, data.evaluations.toLocaleString("en-US") + " evaluations"];
if (data.requested_method === "sample") {
  metadata.push("Sample plan covered all combinations");
}
if (data.method === "sample" || data.requested_method === "sample") {
  if (data.samples != null) metadata.push(data.samples + " permutations");
  // Display the original integer, including seeds beyond JS safe precision.
  const seed = byId("data").textContent.match(/"seed":(-?\d+)\b/);
  if (seed) metadata.push("Seed " + seed[1]);
}
show("method", metadata.join("  ·  "));
show("intro", loss
  ? "A positive gain means revealing the fields made the same answer easier for the model to predict."
  : "A positive gain means task scores improved when the model saw the fields.");
show("metric", loss ? "Weighted H_TR" : "Weighted utility");
show("control", control + " gain");
show("controlCol", control);
show("original", signed(data.weighted));
show("pooled", signed(data.pooled));
const hasErrors = data.method === "sample" && fields.every(f => f.permutation_se);
show("explanation", description + (hasErrors
  ? " SE describes order sampling with model responses held fixed. It applies to the original and control columns only. At least two sampled orders are required."
  : ""));
function originalScore(row, value, error) {
  const cell = score(row, value);
  if (!hasErrors) return;
  const display = error == null ? "N/A" : signed(error).replace(/^\+/, "");
  add(cell, "br");
  add(cell, "small", "SE " + display);
}
show("rules", loss
  ? "For each output unit, gain equals 1 − (loss with all fields supplied / loss with all fields hidden). The pooled score uses that same formula on the sums of losses, including every unit regardless of weight."
  : "For each output unit, gain equals the task score with all fields supplied minus its score with all fields hidden. Scores range from 0 to 1. The uniform gain averages the differences across every unit regardless of weight.");
show("support", loss
  ? "H_TR averages gains using the chosen priorities. A unit needs a baseline loss above 10⁻⁸ to have a defined gain. Coverage measures the share of weight with defined gains. At least 99% must be covered. Weights then sum to one across those units. N/A means the score is unavailable."
  : "Weighted gain averages differences using the chosen priorities. Coverage measures the share of weight with defined gains. A weighted score requires at least one positive weight.");
const maxWeight = data.weights.reduce((top, w) => Math.max(top, w), 0) || 1;
const supported = data.baseline.map(value => !loss || value > 1e-8);
const sliderMax = Math.min(Number.MAX_VALUE, maxWeight * 2);
const controls = data.units.map((name, i) => {
  const saved = data.weights[i];
  const row = add(byId("controls"), "div", null, "unit");
  const heading = add(row, "div", null, "between");
  const label = add(heading, "label", null, "name");
  const check = add(label, "input");
  check.type = "checkbox";
  add(label, "span", name);
  add(heading, "small", "Gain " + signed(data.gains[i]));
  const tools = add(row, "div", null, "tools");
  const slider = add(tools, "input");
  const number = add(tools, "input");
  slider.type = "range";
  number.type = "number";
  for (const input of [slider, number]) {
    input.min = "0";
    input.step = "any";
    input.setAttribute("aria-label", (input === slider ? "Adjust " : "Weight for ") + name);
  }
  function reset() {
    check.checked = saved > 0;
    slider.max = sliderMax;
    slider.value = number.value = saved;
  }
  reset();
  check.onchange = () => {
    if (check.checked && !(Number(number.value) > 0)) {
      slider.value = number.value = saved || maxWeight;
    }
    refresh();
  };
  slider.oninput = () => {
    number.value = Number(Number(slider.value).toPrecision(5));
    refresh();
  };
  number.oninput = () => {
    slider.max = Math.max(sliderMax, Number(number.value) || 0);
    slider.value = Math.max(0, Number(number.value) || 0);
    refresh();
  };
  const raw = add(byId("measurements"), "tr");
  add(raw, "th", name).scope = "row";
  [saved, data.baseline[i], data.full[i]].forEach(value => add(raw, "td", value));
  score(raw, data.gains[i], true);
  const headingCell = document.createElement("th");
  headingCell.textContent = name;
  headingCell.scope = "col";
  const note = add(headingCell, "span");
  return {row, check, slider, number, reset, note, headingCell};
});
const peak = fields.reduce((top, f) =>
  f.units.reduce((t, v) => Math.max(t, Math.abs(v || 0)), top), 0);
show("legend", "Color intensity scales with the absolute effect" +
  (peak ? " up to " + signed(peak).slice(1) : "") +
  ". Off means zero weight. N/A indicates an undefined effect.");
// Bound the number of live cells even for reports with thousands of units.
const pageSize = 16;
let start = 0, matrix = [];
function matrixRow(field) {
  const row = add(byId("cells"), "tr");
  add(row, "th", field.field).scope = "row";
  field.units.slice(start, start + pageSize).forEach(value => {
    const cell = score(row, value);
    if (value == null) return;
    const fraction = peak ? Math.sqrt(Math.abs(value) / peak) : 0;
    const target = value < 0 ? [163,65,27] : [0,110,96];
    const rgb = [244,246,246].map((c, i) => Math.round(c + fraction * (target[i] - c)));
    cell.style.backgroundColor = "rgb(" + rgb.join(",") + ")";
    // Choose the higher-contrast text color using relative luminance.
    const [r,g,b] = rgb.map(c => c <= 10 ? c/3294.6 : ((c/255+.055)/1.055)**2.4);
    cell.style.color = .2126*r + .7152*g + .0722*b < .179 ? "white" : "black";
  });
  return row;
}
function drawPage(offset) {
  start = offset;
  const end = Math.min(start + pageSize, controls.length);
  byId("pages").hidden = controls.length <= pageSize;
  byId("previous").disabled = start === 0;
  byId("next").disabled = end === controls.length;
  show("range", (start+1) + " to " + end + " of " + controls.length);
  const header = byId("units");
  header.replaceChildren(header.firstElementChild, ...controls.slice(start, end).map(c => c.headingCell));
  byId("cells").replaceChildren();
  byId("heat").parentElement.scrollLeft = 0;
  matrix = fields.map(matrixRow);
  refresh();
}
// Near 99%, a binary floating-point sum can cross the cutoff in either
// direction. Compare decimal weights exactly on a common integer scale.
function meetsThreshold(weights, coverage) {
  if (Math.abs(coverage - .99) > 1e-11) return coverage >= .99;
  const decimals = weights.map(value => {
    const [digits, exp] = String(value).split("e");
    const [whole, part = ""] = digits.split(".");
    return [BigInt(whole + part), Number(exp || 0) - part.length];
  });
  const base = Math.min(...decimals.map(d => d[1]));
  const margin = decimals.reduce((sum, [digits, exp], i) =>
    sum + digits * 10n ** BigInt(exp - base) * (supported[i] ? 1n : -99n), 0n);
  return margin >= 0n;
}
function refresh() {
  const weights = controls.map(({row, check, slider, number, note, headingCell}) => {
    const enabled = check.checked;
    slider.disabled = number.disabled = !enabled;
    const w = enabled ? number.valueAsNumber : 0;
    const active = w > 0;
    row.classList.toggle("off", !active);
    headingCell.classList.toggle("inactive", !active);
    note.textContent = active ? "Weight " + w : "Off";
    return w;
  });
  const invalid = weights.some(w => !Number.isFinite(w) || w < 0);
  const same = weights.every((w,i) => w === data.weights[i]);
  // Normalize before summing so a large common scale cannot overflow.
  const scale = weights.reduce((t, w) => Math.max(t, w), 0);
  const ratios = weights.map(w => !invalid && scale > 0 ? w / scale : 0);
  const valid = ratios.map((w,i) => supported[i] ? w : 0);
  const sum = arr => arr.reduce((a,b) => a + b, 0);
  const total = sum(ratios);
  const retained = sum(valid);
  const coverage = same ? data.coverage : total ? retained / total : null;
  const enough = retained > 0 && meetsThreshold(weights, coverage);
  function combine(values, original) {
    if (same) return original;
    if (!enough || values.some((v,i) => valid[i] > 0 && v == null)) return null;
    const score = sum(values.map((v,i) => valid[i] ? (valid[i] / retained) * v : 0));
    return Number.isFinite(score) ? score : null;
  }
  const current = combine(data.gains, data.weighted);
  const warning = invalid ? "Enter a nonnegative weight for each enabled unit."
    : !total ? "Choose at least one positive weight to rank the fields."
    : !enough ? "Coverage is below 99%. Reduce the weight on units marked N/A."
    : current == null ? "Weighted gain is outside the numeric range." : "";
  show("current", signed(current));
  show("state", same ? "Current priorities" : "Adjusted priorities");
  show("active", weights.filter(w => w > 0).length + " of " + weights.length + " units weighted");
  show("coverage", coverage == null ? "N/A" :
    !enough && coverage >= .9895 ? "<99%" : Number((coverage*100).toFixed(1)) + "%");
  show("status", warning || "The " + control.toLowerCase() +
    " comparison stays fixed, including units with zero weight.");
  byId("status").classList.toggle("warn", !!warning);
  const sorted = fields.map((f,i) => ({f, i, value:combine(f.units, f.weighted)}));
  const magnitude = byId("order").value === "magnitude";
  const key = value => magnitude ? Math.abs(value) : value;
  show("rankingNote", sorted.every(row => row.value == null)
    ? "Current scores are unavailable. Fields appear in input order."
    : magnitude ? "The largest effect comes first, whether it helps or hurts."
    : "Fields run from the highest current gain to the lowest.");
  sorted.sort((a,b) => a.value == null ? (b.value == null ? 0 : 1)
    : b.value == null ? -1 : key(b.value) - key(a.value));
  const limit = sorted.reduce((t, item) => Math.max(t, Math.abs(item.value || 0)), 0) || 1;
  byId("ranks").replaceChildren();
  sorted.forEach(({f, i, value}) => {
    const row = add(byId("ranks"), "tr");
    add(row, "th", f.field).scope = "row";
    const track = add(add(row, "td"), "div", null, "track");
    track.setAttribute("aria-hidden", "true");
    if (value) {
      const bar = add(track, "i", null, value < 0 ? "minus" : "");
      bar.style.width = Math.abs(value) / limit * 50 + "%";
    }
    score(row, value, true);
    originalScore(row, f.weighted, f.permutation_se?.weighted);
    originalScore(row, f.pooled, f.permutation_se?.pooled);
    byId("cells").appendChild(matrix[i]);
  });
}
byId("previous").onclick = () => drawPage(start - pageSize);
byId("next").onclick = () => drawPage(start + pageSize);
byId("order").onchange = refresh;
byId("reset").onclick = () => {
  controls.forEach(c => c.reset());
  byId("order").selectedIndex = 0;
  drawPage(0);
};
drawPage(0);
</script>
</body>
</html>
"""
