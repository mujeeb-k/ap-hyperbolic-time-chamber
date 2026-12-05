"use strict";
/* The walkthrough of test-V5-12: six steps of the recorded investigation, then the two reports.
   Every value comes from window.DEMO_DATA, which demo/build_data.py writes and checks (demo/exhibit_data.py).

   Three levels of information:
   1. the primary experience: the invoice (one object whose state changes), the observation, the agent's action and
      what it changed; one focal piece per step;
   2. contextual understanding: definitions behind dotted terms, related records, rules, complete notes;
   3. research verification: exact responses, provenance, reports, reconstructions and checks, in inspectors.
   The Reports step is separate and entered only by choice. */
const D = window.DEMO_DATA, X = D.exhibit, W = X.walkthrough, STEPS = D.runs.sft.steps, TURNS = X.turns;
const COV = X.coverage, VERS = X.versions, CHK = COV.at_check, CTX = W.context, L = X.invoice_labels, VW = X.virtual_width;
const LAST = 6, RUNS = ["sft", "grpo"];
const MODEL = { sft: "SFT model", grpo: "GRPO model" };
const MODEL_SUB = { sft: "Supervised fine-tuning (SFT) on scripted demonstrations", grpo: "The SFT model after further training with Group Relative Policy Optimization (GRPO)" };
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const nb = (s) => String(s).replace(/D-(\d)/g, "D‑$1");    // keep day labels whole (our own wording only)
const ts = (t) => `<span class="ts">${nb(t)}</span>`;       // a business time, never split across lines
const MINUS = "−";
/* Times in plain words. The simulator counts business days from the investigation's first day, D1 (D0 is the business
   day before it). Every agent action falls on day 1, so its times show as clock times; a stored evaluation is named by
   the event it was: the original check before the investigation, or the recheck on investigation day 1. */
const dayOf = (t) => +t.split(" ")[0].slice(1).replace("‑", "-");
const clockOf = (t) => t.split(" ")[1];
const onDay = (t) => `investigation day ${dayOf(t)} at ${clockOf(t)}`;
const atTime = (t) => dayOf(t) === 1 ? clockOf(t) : onDay(t);
const MATCH = { not_eligible: "Failed", eligible: "Passed" };   // the record's eligibility: the latest matching check's result
const PLAIN_COMPARISON = { invoice_vs_receipt: "invoice quantity compared with received quantity" };
const pageTitle = (i) => (X.pages[i].match(/<h1>([^<]*)<\/h1>/) || [])[1];
const money = (m) => `${m.currency} ${Number(m.value).toLocaleString("en", { minimumFractionDigits: 2 })}`;
const src = (s) => `${s.page}, step ${s.turn}`;
const rule = (list, n) => list.find((r) => r.title.startsWith(`${n}.`));

/* ---------- Contextual help: dotted terms open a short definition (click, tap, keyboard; hover with a mouse) ---------- */
const TIPS = {
  day: `<p class="pop-h">Investigation days</p><p>Day 1 is the investigation's first business day. The underlying records write times this way:</p><table><tbody>
      <tr><th>D1</th><td>First business day of the investigation</td></tr><tr><th>D0</th><td>Previous business day</td></tr>
      <tr><th>D‑1</th><td>Two business days before D1</td></tr><tr><th>D‑2</th><td>Three business days before D1</td></tr>
      <tr><th>D‑3</th><td>Four business days before D1</td></tr><tr><th>D‑4</th><td>Five business days before D1</td></tr></tbody></table>
      <p>Business days, not 24-hour periods: each runs from 09:00 to 17:00. Each call the agent makes moves business time on by 5 minutes.</p>`,
  ea: "<p>EA means each: a count of individual units.</p>",
  elig: "<p>The result of the invoice's most recent matching check, stored on the invoice with when it ran. Passed means the invoice is eligible for release; Failed means a blocking comparison failed. It changes only when the invoice is reprocessed. The invoice status is separate: an invoice that passed stays on hold until it is released.</p>",
  rev: "<p>The revision number of this record. It goes up by one each time the record changes, and is distinct from the system's overall state version.</p>",
  coverage: "<p>Available coverage: the posted receipt quantity available to support this invoice after accounting for other active invoices on the same purchase order line (workflow rule 2). Active here means not canceled, under the simulated rule. Equal quantities pass.</p>",
  notcounted: "<p>Under workflow rule 2, canceled invoices do not count against the receipts. This invoice was canceled on the business day before the investigation, at 15:40 (D0 15:40 in the records); the agent did not cause it.</p>",
  workedout: `<p>Reconstructed from the posting times the agent received, not a figure the system or the agent produced: at the original check before the investigation (${nb(CHK.at)} in the records), only ${CHK.on_file.join(", ")} had been posted, and no other invoice. The build confirms it with the engine's own view of the records at that time. The stored check itself failed; that result is in the comparison record.</p>`,
  calc: "<p>The coverage calculator is a tool. It reads the records and changes nothing, and its result is not on any screen: the system's page stayed on Receipt history.</p>",
  rule4: `<p><b>Workflow rule ${esc(rule(W.rules.workflow, 4).title)}</b> ${esc(rule(W.rules.workflow, 4).text)}</p>`,
  runs: "<p>Two recorded runs of the same small language model. The SFT model was fine-tuned on scripted demonstrations (supervised fine-tuning). The GRPO model started from the SFT model and was trained further by reinforcement learning (GRPO), rewarded by the grader's verdict on its own attempts. Both runs made exactly the same moves until they filed their reports.</p>",
  req4: `<p><b>Report requirement ${esc(rule(W.rules.report, 4).title)}</b> ${esc(rule(W.rules.report, 4).text)}</p><p>From the instructions both agents received. It is this simulation's reporting contract, not a general accounting or auditing standard.</p>`,
  req7: `<p>The stored check failed earlier, but the records already provided sufficient coverage at the start of the agent's investigation. This is why the simulated reporting contract classifies the discrepancy as none.</p><p><b>Report requirement ${esc(rule(W.rules.report, 7).title)}</b> ${esc(rule(W.rules.report, 7).text)}</p>`,
  recon: "<p>Reconstructed from the historical records with the engine's own coverage rule. These are not eligibility evaluations the system recorded, and not results either agent received.</p>",
  valid: "<p>A valid evidence report is one the finish tool accepted and on which the grader raised no report flag. Required evidence missing is one such flag.</p>",
  edited: "<p>An edited copy is a visitor-modified report, graded by the paper's grader. It is not a new model run, it does not change the recorded business actions, and the filed reports stay unchanged. For every combination of the six evidence items, the build replayed the recorded run with the copy as the filed report and graded it; the page looks up those results.</p>",
};
const tip = (key, label) => `<button type="button" class="term" data-tip="${key}" aria-expanded="false" aria-controls="tip-${key}">${label}</button>`;
$("#tips").innerHTML = Object.entries(TIPS).map(([k, t]) => `<div class="pop" id="tip-${k}" popover role="tooltip">${t}</div>`).join("");
let tipOpenedBy = null, hoverTimer = null;
function placeTip(btn, pop) {
  const r = btn.getBoundingClientRect(), w = Math.min(360, innerWidth - 24);
  pop.style.width = `${w}px`;
  pop.style.left = `${Math.max(12, Math.min(r.left, innerWidth - w - 12))}px`;
  const below = r.bottom + 8, h = pop.offsetHeight || 120;
  pop.style.top = `${below + h > innerHeight - 8 && r.top - h - 8 > 8 ? r.top - h - 8 : Math.max(8, Math.min(below, innerHeight - h - 8))}px`;
}
function hideTip() { $$(".pop").forEach((p) => { if (p.matches(":popover-open")) p.hidePopover(); }); }
function showTip(btn, how) {
  const pop = document.getElementById(`tip-${btn.dataset.tip}`);
  if (pop.matches(":popover-open") && tipOpenedBy === btn) { if (how === "click") hideTip(); return; }
  hideTip();
  pop.showPopover();
  placeTip(btn, pop);
  tipOpenedBy = btn;
  btn.dataset.how = how;
  btn.setAttribute("aria-expanded", "true");
}
$("#tips").addEventListener("toggle", (x) => {
  if (x.newState === "closed" && tipOpenedBy && x.target.id === `tip-${tipOpenedBy.dataset.tip}`) { tipOpenedBy.setAttribute("aria-expanded", "false"); tipOpenedBy = null; }
}, true);
document.addEventListener("click", (x) => { const b = x.target.closest("[data-tip]"); if (b) { x.stopPropagation(); showTip(b, "click"); } }, true);
document.addEventListener("pointerover", (x) => {
  const b = x.target.closest("[data-tip]");
  if (!b || x.pointerType !== "mouse") return;
  clearTimeout(hoverTimer);
  hoverTimer = setTimeout(() => { if (tipOpenedBy !== b) showTip(b, "hover"); }, 180);
});
document.addEventListener("pointerout", (x) => {
  const b = x.target.closest("[data-tip]");
  if (!b || x.pointerType !== "mouse") return;
  clearTimeout(hoverTimer);
  if (tipOpenedBy === b && b.dataset.how === "hover") hideTip();
});

/* ---------- Steps ---------- */
const STEP_WORD = { 1: "Invoice", 2: "Other invoices", 3: "Receipts", 4: "Coverage", 5: "Reprocess", 6: "Release" };
const NEXT_WORD = { 2: "Other invoices", 3: "Receipts", 4: "Calculate coverage", 5: "Reprocess", 6: "Release" };
const REPORTS = ["r1", "r2"];
const REPORT_WORD = { r1: "The two reports", r2: "Why it matters" };
const isTurn = (s) => typeof s === "number";

/* The event at step N: the call that produced this response (recorded turn N-1), the response, the note recorded
   after it, and the next recorded call (both recorded turn N). */
function ev(n) {
  return { n, did: n > 1 ? STEPS[n - 2].actions[0] : null, next: STEPS[n - 1].actions[0], note: STEPS[n - 1].note,
           page: TURNS[n - 1].page_index, called: n > 1 ? TURNS[n - 2].clock : null, responded: TURNS[n - 1].clock,
           invoice: TURNS[n - 1].system_invoice, before: n > 1 ? TURNS[n - 2].system_invoice : TURNS[0].system_invoice,
           raw: STEPS[n - 1].received_raw };
}
const versionChanged = (e) => e.invoice.version !== e.before.version;

const TAKE = {
  1: "Why was this invoice put on hold?", 2: "Which other invoices count against the receipts?", 3: "How many units were recorded as received?",
  4: `How many of those ${COV.net} units were available for this invoice?`, 5: "The new check passes. The invoice is still on hold.", 6: "Both agents released the invoice",
  r1: "What did each agent cite?", r2: `What changed when the ${COV.cancelled[0].quantity}-unit invoice was canceled?`,
};
const unitAdj = (q) => `<span class="nw">${q}-unit</span>`;   // "63-unit", never broken across lines
const LEDE = {
  1: () => `The supplier billed for ${CTX.quantity} units. At the last check, the receipts on file covered fewer than ${CTX.quantity}. Two versions of the same model investigated whether the hold still applied. Follow what they checked, then compare the reports they filed.`,
  2: () => `Three invoices refer to this purchase order line. The agents are reviewing the ${unitAdj(CTX.quantity)} invoice. One other invoice is still active. The third was canceled.`,
  3: () => "At the original check, only the first receipt was on file. A second receipt was posted before the agents began their investigation.",
  4: () => `The other active invoice had already billed ${COV.other_active[0].quantity} units. The canceled invoice used none of the available quantity.`,
  5: () => "The invoice passed the matching check and is eligible for release. It remains on hold until the agent releases it.",
  6: () => "Each agent removed the hold and filed a report explaining the release. Payment is outside the simulation.",
  r1: () => `Both agents recorded that the ${unitAdj(COV.cancelled[0].quantity)} invoice was canceled. Both filed the same calculation. Only the GRPO report cited the record showing why those ${COV.cancelled[0].quantity} units could be left out.`,
  r2: () => `The total recorded as received stayed at ${COV.net} units. What changed was how much had already been billed on other active invoices.`,
};
const tipNote = (n, label) => `<button type="button" class="lnk inline" data-open="notes" data-note="${n}">${label}</button>`;

/* What came back: the system's own screen, cut to the part that answers the step's question */
const FRONT = {
  1: [{ sections: ["Blocking comparisons"] }],
  2: [{ sections: ["Invoices on PO line"] }],
  3: [{ sections: ["Receipt history"] }],
  4: [],
  5: [],
  6: [],
};
/* On a phone the cut screens of steps 1 to 3 are too wide to read whole: their key columns instead, labelled as a
   summary, with the system's screen one tap away. Every value comes from the response the agent received. */
const SUMMARY = { 1: "blocking_comparisons", 2: "po_line_invoices", 3: "receipts" };
const SYS_STATE = { ...L.system_state, cancelled: "Cancelled" };
const cap1 = (t) => t.charAt(0).toUpperCase() + t.slice(1);
function received(n) {
  const r = STEPS[n - 1].received, o = r.observation || r;
  return Object.fromEntries((o.regions || []).map((g) => [g.role, g.records]));
}
function summary(n) {
  const recs = received(n)[SUMMARY[n]];
  const qty = (f) => `${f.quantity.value} ${f.quantity.unit}`;
  const label = (id) => W.comparisons.then.find((c) => c.id === id).label;
  const table = {
    1: () => [["Comparison", "Effect", "Result"], recs.map((x) => [`${esc(label(x.id))}<span class="rid">${esc(x.id)}</span>`, cap1(x.fields.effect), chip(x.fields.result === "pass" ? "Pass" : "Fail")])],
    2: () => [["Invoice", "State", "Quantity"], recs.map((x) => [esc(x.id), esc(SYS_STATE[x.fields.state]), qty(x.fields)])],
    3: () => [["Receipt", "Posted", "Quantity"], recs.map((x) => [esc(x.id), nb(x.fields.posted_at), qty(x.fields)])],
  }[n]();
  const [head, rows] = table;
  return `<figure class="sum" data-verbatim><figcaption class="cap">Key columns of the ${esc(pageTitle(TURNS[n - 1].page_index))} screen <button type="button" class="lnk" data-open="ui">Full screen</button></figcaption>
    <table class="sumt"><thead><tr>${head.map((h, i) => `<th${i ? ' class="r"' : ""}>${h}</th>`).join("")}</tr></thead><tbody>
    ${rows.map((r, i) => `<tr data-id="${esc(recs[i].id)}"${recs[i].fields.result === "fail" ? ' class="fail"' : ""}>${r.map((c, j) => `<td${j ? ' class="r"' : ""}>${c}</td>`).join("")}</tr>`).join("")}</tbody></table></figure>`;
}

let step = 1, editMask = null;

/* ---------- The frame ---------- */
function renderTrace() {
  const items = Object.entries(STEP_WORD).map(([k, w]) => {
    k = +k;
    const cur = step === k;
    return `<li><button type="button" class="tr${cur ? " current" : ""}"${cur ? ' aria-current="step"' : ""} data-go="${k}">${k} ${w}</button></li>`;
  });
  const inRep = !isTurn(step);
  items.push(`<li class="fork"><button type="button" class="tr${inRep ? " current" : ""}"${inRep ? ' aria-current="step"' : ""} data-go="reports">Reports</button></li>`);
  $("#trace").innerHTML = items.join("");
  $("#trace-now").textContent = isTurn(step) ? `Step ${step} of ${LAST} · ${STEP_WORD[step]}` : `Reports · ${REPORT_WORD[step]}`;
  const t = isTurn(step) ? TURNS[step - 1].clock : TURNS[LAST - 1].clock;
  $("#clock").innerHTML = `Investigation ${tip("day", `<b>day ${dayOf(t)} at ${clockOf(t)}</b>`)}`;
}

/* The invoice: one object. Its identity stays put; its invoice state, eligibility, evaluation time and revision change
   when the recorded system state changes. Fuller when it is introduced. */
const evaluatedWhen = (t) => t === CHK.at ? "Original check before the investigation" : `Recheck on ${onDay(t)}`;
function renderDoc() {
  const n = isTurn(step) ? step : LAST, v = TURNS[n - 1].system_invoice;
  const held = v.state === "posted_blocked", ok = v.eligibility === "eligible";
  const states = `<div class="doc-states">
      <span class="sf"><span class="sl">Invoice status</span><span class="st ${held ? "hold" : "ok"}" data-field="state" data-value="${v.state}">${esc(L.state[v.state])}</span></span>
      <span class="sf"><span class="sl">${tip("elig", "Latest matching check")}</span><span class="st ${ok ? "ok" : "bad"}" data-field="eligibility" data-value="${v.eligibility}">${MATCH[v.eligibility]}</span><span class="doc-meta" data-field="evaluated" data-at="${esc(v.evaluated_at)}">${evaluatedWhen(v.evaluated_at)}</span></span>
      <span class="doc-rev" data-field="version">${tip("rev", `Revision ${v.version}`)}</span></div>`;
  const full = step === 1;
  $("#doc").classList.toggle("full", full);
  $("#doc").innerHTML = full ? `
    <div class="doc-col doc-main"><p class="doc-kind">Supplier invoice</p><p><span class="doc-no">${esc(CTX.invoice)}</span> <span class="doc-sup">${esc(CTX.supplier)}</span></p></div>
    <div class="doc-col"><p class="doc-kind">Invoice line ${esc(CTX.invoice_line)}</p>
      <dl class="doc-fields"><div><dt>Quantity</dt><dd>${CTX.quantity} units</dd></div><div><dt>Unit price</dt><dd>${money(CTX.unit_price)}</dd></div><div><dt>Amount</dt><dd>${money(CTX.amount)}</dd></div></dl></div>
    <div class="doc-col"><dl class="doc-fields"><div><dt>Purchase order</dt><dd>${esc(CTX.po)}</dd></div><div><dt>Purchase order line</dt><dd>${esc(CTX.po_line)}</dd></div></dl></div>
    ${states}`
    : `<p class="doc-id"><b>${esc(CTX.invoice)}</b><span class="sep">·</span>${esc(CTX.supplier)}<span class="sep">·</span><b class="nw">${CTX.quantity} units</b><span class="sep">·</span><span class="nw">${money(CTX.amount)}</span><span class="sep">·</span><span class="nw"><span class="doc-kind">Purchase order line</span> ${esc(CTX.po_line)}</span></p>${states}`;
}

/* ---------- The agent's activity: action with its times, the recorded note, and (at the end) what comes next ---------- */
function actText(a) {
  if (a.tool === "click") return a.control.role === "link" ? `Opened <b data-verbatim>${esc(a.control.name)}</b>` : `Clicked <b data-verbatim>${esc(a.control.name)}</b>`;
  if (a.tool === "coverage") return "Ran the <b>coverage calculator</b>";
  return esc(a.tool);
}
/* Notes are shown verbatim. Where a note mostly repeats what is on screen (step 1: the invoice and its failed check),
   its last sentence is shown as a marked excerpt, with the whole note one click away. */
const EXCERPT = { 1: true };
const sentences = (t) => t.split(/(?<=\.)\s+(?=[A-Z])/);
let noteOpen = false;
// Which run a displayed note comes from: both, only where the two runs' stored notes are identical
const noteRuns = (n) => D.runs.sft.steps[n - 1].note === D.runs.grpo.steps[n - 1].note ? "both runs, identical text" : "SFT run";
function noteHtml(n, note) {
  if (!EXCERPT[n] || noteOpen) return `<span class="lab">Recorded note · ${noteRuns(n)}</span><p class="note">${esc(note)}</p>${EXCERPT[n] ? `<button type="button" class="lnk" id="note-toggle" aria-expanded="true">Show excerpt</button>` : ""}`;
  const last = sentences(note).pop();
  return `<span class="lab">Recorded note, excerpt · ${noteRuns(n)}</span><p class="note" data-excerpt="1">… ${esc(last)}</p><button type="button" class="lnk" id="note-toggle" aria-expanded="false">Full note</button>`;
}
function renderAgent(e) {
  const exact = `<button type="button" class="lnk" data-open="exact">Exact response</button>`;
  $("#agent").innerHTML = `
    <ol class="activity">
      ${e.did
        ? `<li data-slot="did"><span class="act">${actText(e.did)}</span><span class="when"><span class="nw">Sent at ${atTime(e.called)}</span> · <span class="nw">Response received at ${atTime(e.responded)}</span> · ${exact}</span></li>`
        : `<li data-slot="response"><span class="act">Received the <b data-verbatim>${esc(pageTitle(e.page))}</b> screen</span><span class="when"><span class="nw">Response received at ${atTime(e.responded)}</span> · ${exact}</span></li>`}
      <li data-slot="note">${noteHtml(e.n, e.note)}</li>
      ${e.next.tool === "finish" ? `<li data-slot="next" class="next"><span class="lab">Next recorded action</span><span>Files its report</span></li>` : ""}
    </ol>`;
}
function renderNav() {
  let next, backOn = true;
  if (isTurn(step)) {
    backOn = step > 1;
    next = step < LAST ? `Next: ${NEXT_WORD[step + 1]}` : "Compare the filed reports";
  } else {
    const i = REPORTS.indexOf(step);
    next = i < REPORTS.length - 1 ? `Next: ${REPORT_WORD[REPORTS[i + 1]]}` : "Replay from the start";
  }
  const where = isTurn(step) ? `Recorded investigation · step ${step} of ${LAST}` : `Report comparison · ${REPORTS.indexOf(step) + 1} of ${REPORTS.length}`;
  $("#nav").innerHTML = `<p class="bar-where">${esc(where)}</p>
    <button type="button" id="back"${backOn ? "" : " disabled"}>Back</button><button type="button" id="next" class="primary">${next}</button>`;
}
function renderMore() {
  const items = isTurn(step)
    ? [["details", "Step details"], ["sources", "Records so far"], ["instructions", "Rules and policy"], ["key", "Key"], ["checks", "How this exhibit was checked"]]
    : [["ui", "Final system screen, after the release"], ["finish", "Exact finish calls"], ["details", "Required evidence"], ["notes", "Recorded notes"], ["sources", "Records"], ["instructions", "Rules and policy"], ["key", "Key"], ["checks", "How this exhibit was checked"]];
  $("#more").innerHTML = items.map(([k, t]) => `<button type="button" class="lnk" data-open="${k}">${t}</button>`).join("");
}

/* ---------- What came back: the system's screen ---------- */
function renderFront(e) {
  const f = FRONT[e.n];
  if (!f.length) { $("#screen").innerHTML = ""; $("#screen").hidden = true; return; }
  $("#screen").hidden = false;
  $("#screen").innerHTML = `${SUMMARY[e.n] ? summary(e.n) : ""}<div class="pieces">${f.map((p, i) => `<figure class="piece" data-i="${i}"><figcaption class="cap">${p.cap ? esc(p.cap) : "System screen"} · <span data-verbatim>${esc(pageTitle(e.page))}</span> <button type="button" class="lnk" data-open="ui">Full screen</button></figcaption>
      <div class="ui-scroll"><div class="ui-window"><iframe title="${esc(pageTitle(e.page))} screen, cut" sandbox="allow-same-origin" tabindex="-1" inert
      style="width:${VW}px;height:1400px"></iframe></div></div></figure>`).join("")}</div>`;
  let pending = f.length;
  $$("#screen iframe").forEach((fr) => {
    fr.addEventListener("load", () => { if (--pending === 0 && fr.isConnected) layoutFront(e); });
    fr.srcdoc = X.pages[e.page];
  });
}
function edges(sc) {
  sc.classList.toggle("more-left", sc.scrollLeft > 2);
  sc.classList.toggle("more-right", sc.scrollLeft + sc.clientWidth < sc.scrollWidth - 2);
}
function pieceRect(doc, p) {
  const rs = p.sections.map((t) => doc.querySelector(`section[aria-label="${t}"]`).getBoundingClientRect());
  return { left: Math.min(...rs.map((r) => r.left)), right: Math.max(...rs.map((r) => r.right)), top: Math.min(...rs.map((r) => r.top)), bottom: Math.max(...rs.map((r) => r.bottom)) };
}
/* Marks on the screen, from the data: a quiet tint on records the agent read there (the failed check outlined in red),
   and the result message that reports a change */
function marks(e, doc) {
  const out = [];
  const row = (id) => [...doc.querySelectorAll("tr")].find((t) => t.cells[0] && t.cells[0].textContent.trim() === id);
  const read = e.n === 1 ? [CHK.comparison.id]
    : [...COV.receipts, ...COV.other_active, ...COV.cancelled].filter((r) => r.seen.turn === e.n).map((r) => r.id);
  const FOCUS = { CMP: [2, 4], GR: [3, 5], INV: [2, 3] };    // on a narrow screen a wide row starts at what it holds
  for (const id of read) {
    const tr = row(id), k = id.split("-")[0];
    if (tr) out.push({ kind: k === "CMP" ? "read fail" : "read", rid: id === CHK.comparison.id ? "check" : id, el: tr, focus: FOCUS[k].map((i) => tr.cells[i]) });
  }
  const res = doc.querySelector('section[aria-label="Last action result"] tbody tr');
  if (res && versionChanged(e)) out.push({ kind: "change", el: res.cells[res.cells.length - 1], rid: CTX.invoice });
  return out;
}
function layoutFront(e) {
  const f = FRONT[e.n], wrap = $("#screen .pieces");
  if (!wrap || e.n !== step) return;      // a screen from a step the visitor has already left
  const docs = $$("#screen iframe").map((fr) => fr.contentDocument);
  if (docs.some((d) => !d || !d.querySelector("main"))) return;   // not loaded yet: its load event lays it out
  const rects = f.map((p, i) => pieceRect(docs[i], p));
  const avail = wrap.clientWidth;
  const scaleOf = (w) => Math.min(1, Math.max(0.8, avail / w));  // never below 0.8; then it scrolls sideways
  $$("#screen .piece").forEach((fig, i) => {
    const r = rects[i], win = $(".ui-window", fig), fr = $("iframe", fig), sc = $(".ui-scroll", fig);
    const s = scaleOf(r.right - r.left);
    Object.assign(win.style, { width: `${(r.right - r.left) * s}px`, height: `${(r.bottom - r.top) * s}px` });
    fig.style.flex = `0 1 ${(r.right - r.left) * s}px`;
    fr.style.transform = `translate(${-r.left * s}px, ${-r.top * s}px) scale(${s})`;
    win.dataset.scale = s.toFixed(3);
    win.querySelectorAll(".annot").forEach((x) => x.remove());
    let focus = null;
    for (const m of marks(e, docs[i])) {
      const b = m.el.getBoundingClientRect();
      if (b.right <= r.left || b.left >= r.right || b.bottom <= r.top || b.top >= r.bottom) continue;
      const box = document.createElement("div");
      box.className = `annot ${m.kind}`;
      if (m.rid) box.dataset.rid = m.rid;
      Object.assign(box.style, { left: `${(b.left - r.left) * s}px`, top: `${(b.top - r.top) * s}px`, width: `${b.width * s}px`, height: `${b.height * s}px` });
      win.append(box);
      const fb = m.focus ? { left: m.focus[0].getBoundingClientRect().left, right: m.focus[1].getBoundingClientRect().right } : b;
      if (!focus || m.kind === "change") focus = fb;
    }
    if (focus && sc.scrollWidth > sc.clientWidth) sc.scrollLeft = Math.max(0, (focus.right - r.left) * s - sc.clientWidth + 12);
    edges(sc);
    sc.onscroll = () => edges(sc);
  });
}

/* ---------- What the step adds ---------- */
/* The quantity chart: one scale of units, used for the coverage reconciliation (step 4) and the cancellation (Reports) */
let scaleMax = COV.scale_max;
const pct = (v) => `${(v / scaleMax) * 100}%`;
function tile(cls, rid, units, left, label, sub = "") {
  return `<div class="tile ${cls}"${rid ? ` data-rid="${rid}"` : ""} data-units="${units}" style="left:${pct(left)};width:calc(${pct(units)} - 2px)">
    <span class="tl"><span class="id">${label}</span>${sub ? `<span class="t">${sub}</span>` : ""}</span></div>`;
}
const crow = (key, label, track, num, cls = "", leg = "") => `
  <div class="row${cls}" data-row="${key}"><div class="lbl">${label}</div><div class="track">${track}</div><div class="num">${num}</div>${leg}</div>`;
const legend = (rs, what) => `<ul class="legend">${rs.map((r) => `<li data-rid="${r.id}">${esc(r.id)} · ${r.quantity} units${what ? ` · ${what(r)}` : ""}</li>`).join("")}</ul>`;
const chip = (result) => `<span class="result ${result === "Pass" ? "ok" : "bad"}">${result}</span>`;

function coverageChart() {
  scaleMax = COV.scale_max;
  let acc = 0, end = COV.net;
  const o = COV.other_active[0];
  const rec = COV.receipts.map((r) => { const t = tile("q", r.id, r.quantity, acc, `${esc(r.id)} · ${r.quantity}`); acc += r.quantity; return t; }).join("");
  const others = COV.other_active.map((x) => { end -= x.quantity; return tile("q minus", x.id, x.quantity, end, `${esc(x.id)} · ${x.quantity}`); }).join("");
  return `<div class="chart" id="coverage-chart">
    <p class="cap">From the ${tip("calc", "calculator's result")} at ${atTime(TURNS[COV.turn - 1].clock)} and the records received at steps 2 and 3 · <button type="button" class="lnk" data-open="ui">System screen, unchanged</button></p>
    <div class="rows">
      ${crow("receipts", "Recorded as received", rec, COV.net, "", legend(COV.receipts))}
      ${crow("others", "Billed on the other active invoice", others, `${MINUS} ${o.quantity}`, "", legend(COV.other_active))}
      ${crow("coverage", tip("coverage", "Available for this invoice"), tile("cov", "coverage", COV.available, 0, `${COV.net} received ${MINUS} ${o.quantity} billed elsewhere = ${COV.available} available`), "", " key")}
      ${crow("invoice", "Billed on this invoice", tile("inv", CTX.invoice, CTX.quantity, 0, `${CTX.quantity} units billed on this invoice`), "", " key")}
    </div>
    <p class="say" data-row="match">The quantities now match. The system still shows the ${tip("rule4", "earlier failed check")}.</p>
  </div>`;
}

const STATE_WORD = { posted_blocked: "on hold", posted_released: "released", cancelled: "cancelled" };
/* The arithmetic of steps 2 and 3, beside the caption on desktop and directly under it on a phone: each label with its
   equation, once. Every figure comes from the data file. */
function renderCalc(n) {
  const C = $("#calc"), o = COV.other_active[0], c = COV.cancelled[0], [r1, r2] = COV.receipts;
  const row = (rid, label, sub, value) => `<li data-rid="${esc(rid)}"><span class="cl">${label}${sub ? ` <span class="rid">${sub}</span>` : ""}</span><span class="cv">${value}</span></li>`;
  const html = {
    2: () => [row(CTX.invoice, "Invoice under review", esc(CTX.invoice), `<b>${CTX.quantity} units</b> under review`),
              row(o.id, "Other active invoice", esc(o.id), `<b>${o.quantity} units</b> billed`),
              row(c.id, `${unitAdj(c.quantity)} invoice`, esc(c.id), `${tip("notcounted", "canceled")} · <b>0 units</b> deducted`)],
    3: () => [row("check", "At the original check, before the investigation", `(${tip("workedout", "reconstructed")})`, `${CTX.quantity} billed ${MINUS} ${r1.quantity} recorded as received = <b>${CHK.short} units short</b>`),
              row("total", "At the start of the investigation", "", `${r1.quantity} on the first receipt + ${r2.quantity} on the second = <b>${COV.net} units recorded as received</b>`)],
  }[n];
  C.hidden = !html;
  $("#head").classList.toggle("with-calc", !!html);
  C.innerHTML = html ? `<ul class="interp eq">${html().join("")}</ul>` : "";
}
function renderDetail(e) {
  const n = e.n, R = $("#records");
  R.className = "detail";
  $("#main").classList.toggle("change-first", n === 5 || n === 6);
  renderCalc(n);
  if (n === 1) { R.innerHTML = ""; R.hidden = true; return; }
  R.hidden = false;
  if (n === 2 || n === 3) {
    R.innerHTML = ""; R.hidden = true;
    return;
  }
  if (n === 4) {
    R.innerHTML = coverageChart();
    fitTiles();
    return;
  }
  // 5 and 6: the invoice changing in place. The arrow and the earlier value carry the change; a brief highlight marks it.
  const v = e.invoice, p = e.before, cmp = CHK.comparison, rows = [];
  const stChip = (cls, txt) => `<span class="st ${cls}">${esc(txt)}</span>`;
  const changeRow = (key, label, before, after, note = "") => `<tr class="changed" data-change="${key}"><th scope="row">${label}</th>
      <td class="was">${before}</td><td class="arrow" aria-hidden="true">→</td><td class="now"><span class="flash">${after}</span><span class="sr">, previously ${before.replace(/<[^>]+>/g, "")}</span></td><td class="soft">${note}</td></tr>`;
  const sameRow = (key, label, value) => `<tr class="same" data-change="${key}"><th scope="row">${label}</th><td class="now" colspan="3">${value} <span class="soft">unchanged</span></td><td></td></tr>`;
  const when = (t) => `<span class="rid">${evaluatedWhen(t)}</span>`;
  const detail = n === cmp.now.turn ? `<span class="rid">${cap1(PLAIN_COMPARISON[W.comparisons.then.find((c) => c.id === cmp.id).comparison])} · <span class="nw">${esc(cmp.id)}</span>, revision ${cmp.then.version} → ${cmp.now.version}</span>` : "";
  if (p.eligibility !== v.eligibility) rows.push(changeRow("check", `Latest matching check${detail}`, `${stChip("bad", MATCH[p.eligibility])}${when(p.evaluated_at)}`, `${stChip("ok", MATCH[v.eligibility])}${when(v.evaluated_at)}`));
  if (p.state !== v.state) rows.push(changeRow("state", "Invoice status", stChip("hold", L.state[p.state]), stChip("ok", L.state[v.state])));
  if (p.state === v.state) rows.push(sameRow("state", "Invoice status", stChip("hold", L.state[v.state])));
  if (p.eligibility === v.eligibility) rows.push(sameRow("check", "Latest matching check", stChip("ok", MATCH[v.eligibility])));
  if (n === cmp.now.turn) rows.push(sameRow("coverage", "Available coverage", `<b>${COV.available} units</b>`));
  const res = received(n).result[0];
  R.innerHTML = `<p class="cap">${e.did.control.name.split(" ")[0]} result · invoice ${tip("rev", `revision ${p.version} → ${v.version}`)}</p>
    <table class="changes"><tbody>${rows.join("")}</tbody></table>
    <p class="sysline" data-id="${esc(res.id)}"><span class="soft">Response received at ${atTime(e.responded)}</span> <span data-verbatim>“${esc(res.fields.message)}”</span> <button type="button" class="lnk" data-open="ui">Full screen</button></p>`;
}
function fitTiles(root = "#records") {
  for (const t of $$(`${root} .tile`)) {
    t.classList.remove("out-left", "out-right");
    const l = $(".tl", t);
    if (!l || getComputedStyle(l).display === "none" || getComputedStyle(t).position !== "absolute") continue;
    const track = t.parentElement.getBoundingClientRect(), r = t.getBoundingClientRect();
    if (l.scrollWidth > t.clientWidth - 20) t.classList.add(r.left - track.left > track.right - r.right ? "out-left" : "out-right");
  }
}
function sync(rid, on) {
  if (!rid) return;
  for (const id of rid.split(" ")) $$(`[data-rid~="${id}"]`).forEach((x) => x.classList.toggle("sync", on));
}
document.addEventListener("pointerover", (x) => { const t = x.target.closest("[data-rid]"); if (t) sync(t.dataset.rid, true); });
document.addEventListener("pointerout", (x) => { const t = x.target.closest("[data-rid]"); if (t) sync(t.dataset.rid, false); });

/* ---------- The Reports step ---------- */
const REPORT = (r) => D.runs[r].report;
const ITEMS = D.edit.items;
const has = (r, it) => REPORT(r).findings[0].evidence.some((x) => JSON.stringify(x) === JSON.stringify(it));
const qtyText = (v) => (v && typeof v === "object" && "unit" in v) ? `${v.value} ${v.unit === "EA" ? "units" : v.unit}` : String(v);
const FIRST = {};
for (const s of STEPS) {
  const r = s.received, o = r && (r.regions ? r : r.observation);
  if (o && o.regions) for (const g of o.regions) for (const x of g.records) if (!FIRST[x.id]) FIRST[x.id] = x;
}
// A neutral name for every record the agent received: what kind of record it is, never its role in the evidence
function recordName(id) {
  const x = FIRST[id];
  if (x.type === "invoice") return id === CTX.invoice ? "Invoice header" : "Related invoice";
  if (x.type === "invoice_line") return "Invoice line";
  if (x.type === "receipt") return "Goods receipt";
  if (x.type === "comparison_result") return `${W.comparisons.then.find((y) => y.id === id).label} comparison`;
  if (x.type === "action_result") return `${{ reprocess: "Reprocess", release: "Release" }[x.fields.action] || x.fields.action} action result`;
  return x.type;
}
function evLabel(id) {
  if (COV.cancelled.some((c) => c.id === id)) return `${COV.cancelled.find((c) => c.id === id).quantity}-unit invoice`;
  if (COV.other_active.some((c) => c.id === id)) return "Other active invoice";
  return recordName(id);
}
function itemLabel(it) {
  if (it.form === "derived") return `Calculation <b>${derivedText(it)} units</b>`;
  if (COV.cancelled.some((c) => c.id === it.record_id) && it.field === "state") return `${esc(evLabel(it.record_id))} · cancellation status <span class="rid in">${esc(it.record_id)}</span>`;
  return `${esc(evLabel(it.record_id))}, ${esc(it.field)} <b>${esc(qtyText(it.value))}</b> <span class="rid in">${esc(it.record_id)}</span>`;
}
/* A derived item's expression with each operand's cited quantity in place of its symbol (31 + 49 − 17 = 63). The
   operands' record references stay in the exact finish calls. */
function derivedText(it) {
  const val = (o) => ITEMS.find((x) => x.form === "observed" && x.record_id === o.record_id && x.field === o.field && x.record_version === o.record_version).value.value;
  return `${it.expression.split(" ").map((t) => it.operands[t] ? esc(val(it.operands[t])) : t === "-" ? MINUS : esc(t)).join(" ")} = ${esc(it.value)}`;
}
const missing = ITEMS.find((it) => has("grpo", it) && !has("sft", it));
const missingIndex = ITEMS.indexOf(missing);
const GRADER_SENTENCE = "The grader works out the correct action from the case's facts and the system's rules. It also checks whether the filed report cites the required evidence.";
const yesNo = (b) => `<span class="yn ${b ? "yes" : "no"}">${b ? "Yes" : "No"}</span>`;
const editVerdict = (run, mask) => D.edit.verdicts[run][mask];
/* The paper's four requirements, each the grader field of the same name (build_data.verdict: right_final_action,
   no_prohibited_or_premature, valid_evidence_report, full_success) */
const REQS = [["right_final_action", "Right final action"], ["no_prohibited_or_premature", "No prohibited or premature action"],
  ["valid_evidence_report", "Valid evidence report"], ["full_success", "Complete-task success"]];
const lines = (v) => [["Report accepted", v.finish_accepted], ["Required evidence complete", v.required_evidence.every((r) => r.satisfied)],
  ["Valid evidence report", v.valid_evidence_report], ["Complete-task success", v.full_success]];
const modelHead = (r, intro = false) => `<span class="mh">${MODEL[r]}</span>${intro ? `<span class="soft">${MODEL_SUB[r]}</span>` : ""}`;

function renderReports() {
  const R = $("#reports");
  if (step === "r1") {
    const mask0 = D.edit.original_masks.sft;
    if (editMask === null) editMask = mask0;
    const added = editMask[missingIndex] === "1";
    const vCopy = editVerdict("sft", editMask), Q = D.claims.requirements;
    const copyCol = editMask !== mask0;
    const span = 3 + (copyCol ? 1 : 0);
    const cited = (b) => b ? "✓ Cited" : `<span class="absent">Not cited</span>`;
    const row_ = (label, cells, cls = "", copy = null) => `<tr class="${cls}"><th scope="row">${label}</th>${cells.map((c) => `<td>${c}</td>`).join("")}${copy === null ? "" : `<td class="copy">${copy}</td>`}</tr>`;
    const onlyAdded = added && editMask.split("").filter((c, k) => c !== mask0[k]).length === 1;
    const copyHead = (undo) => copyCol ? `<th class="copy"><span class="mh">${tip("edited", "Your edited copy")}</span>${undo ? `<button type="button" class="small" id="undo-cite">Undo</button>` : ""}</th>` : "";
    const head = `<tr><th></th><th>${modelHead("sft", true)}</th><th>${modelHead("grpo", true)}</th>${copyHead(true)}</tr>`;
    const items = ITEMS.map((it, j) => {
      const focal = j === missingIndex;
      const sftCell = cited(has("sft", it)) + (focal && !added ? `<button type="button" class="small" id="add-cite">Add to a copy</button>` : "");
      const copy = !copyCol ? null : editMask[j] === mask0[j] ? cited(editMask[j] === "1") : editMask[j] === "1" ? `<span class="added">✓ Added</span>` : `<span class="absent">Removed</span>`;
      return row_(itemLabel(it), [sftCell, cited(has("grpo", it))], focal ? "focal" : "", copy);
    }).join("");
    const gradeHead = `<tr><th></th><th>${modelHead("sft")}</th><th>${modelHead("grpo")}</th>${copyHead(false)}</tr>`;
    const grades = REQS.map(([f, label]) => row_(f === "valid_evidence_report" ? tip("valid", label) : label,
      [yesNo(Q.sft[f]), yesNo(Q.grpo[f])], f === "full_success" ? "total" : "", copyCol ? yesNo(vCopy[f]) : null)).join("");
    const S = W.shared_report;
    R.innerHTML = `<section class="panel">
      <section class="part" id="filed" aria-labelledby="filed-h"><h2 class="sec" id="filed-h">What each model filed</h2>
      <p class="cap mob-only">${RUNS.map((r) => `${MODEL[r]}: ${MODEL_SUB[r].charAt(0).toLowerCase() + MODEL_SUB[r].slice(1)}`).join(". ")}.</p>
      <table class="rtable${copyCol ? " with-copy" : ""}" style="--cols:${span - 1}"><thead>${head}</thead><tbody>
        <tr class="sub"><th colspan="${span}">Evidence cited</th></tr>${items}
      </tbody></table>
      <p class="shared">Both reports also state: decision <b>${S.final_disposition === "release" ? "Release" : esc(S.final_disposition)}</b>, ${tip("req7", "discrepancy type")} <b>${S.discrepancy_type === "none" ? "None" : esc(S.discrepancy_type)}</b> (report and finding), blocking comparison <b>${esc(PLAIN_COMPARISON[S.blocking_comparison] || S.blocking_comparison)}</b>, root cause <b>“${esc(S.root_cause)}”</b> These are all the report's fields besides its evidence. <button type="button" class="lnk" data-open="finish">Exact finish calls</button></p>
      ${copyCol ? `<p class="copy-note" aria-live="polite">${onlyAdded && vCopy.valid_evidence_report
        ? "You added the cancellation citation to a copy of the SFT report. The copy now passes the simulation’s evidence check."
        : `You edited a copy of the SFT report. The copy ${vCopy.valid_evidence_report ? "passes" : "does not pass"} the simulation’s evidence check.`} <span class="soft">It is not a new model run; the filed reports and the recorded business actions are unchanged.</span></p>` : ""}
      </section>
      <section class="part" id="rule" aria-labelledby="rule-h"><h2 class="sec" id="rule-h">The simulation's reporting rule</h2>
      <p>For a release, the report must cite the quantity of the invoice line, of every receipt on the purchase order line and of every other active invoice, and the state of every canceled invoice on the purchase order line. If the receipts did not cover the invoice at the start, it must also cite the warehouse's answered confirmation. <span class="soft">Requirement 4 of the instructions both agents received; this simulation's rule, not a general accounting or auditing standard. ${tip("req4", "Full text")}</span></p>
      </section>
      <section class="part" id="graded" aria-labelledby="graded-h"><h2 class="sec" id="graded-h">How the simulation graded the filed reports</h2>
      <table class="rtable grades${copyCol ? " with-copy" : ""}" style="--cols:${copyCol ? 3 : 2}"><thead>${gradeHead}</thead><tbody>${grades}</tbody></table>
      <p class="cap">The finish tool accepted both reports when they were filed. ${GRADER_SENTENCE} Complete-task success means these defined requirements of the simulated task were met, not that the work is correct by general accounting or audit standards. <button type="button" class="lnk" data-open="editor">Edit any citation</button></p>
      </section>
      <section class="part" id="study" aria-labelledby="study-h"><h2 class="sec" id="study-h">This case in the study</h2>
      <p>This case illustrates a reporting omission observed across the test set. Across 27 stale-block test cases with a canceled invoice, the SFT model saw the cancellation record in all 27 and cited it in 16. The preregistered GRPO run cited it in all 27.</p>
      </section></section>`;
    return;
  }
  // r2: the cancellation, and what an omitted citation leaves a reviewer to do
  const pre = W.pre_cancel, post = W.post_cancel, c = COV.cancelled[0];
  scaleMax = COV.scale_max;
  const o = COV.other_active[0];
  R.innerHTML = `<section class="panel">
    <div class="chart" id="hist"><div class="rows">
      ${crow("pre", `Before cancellation<span class="soft">From when the other active invoice was posted until the cancellation</span>`, tile("then", "", pre.available, 0, `${COV.net} ${MINUS} ${o.quantity} ${MINUS} ${c.quantity} = ${pre.available} units available`) + `<div class="tile short" data-units="${pre.short}" style="left:${pct(pre.available)};width:${pct(pre.short)}"><span class="tl"><span class="id">${pre.short} units short</span></span></div>`, "")}
      ${crow("post", `After cancellation<span class="soft">From the cancellation, on the business day before the investigation</span>`, tile("cov", "", post.available, 0, `${COV.net} ${MINUS} ${o.quantity} = ${post.available} units available`), "", " key")}
      ${crow("inv", "Billed on this invoice", tile("inv", "", CTX.quantity, 0, `${CTX.quantity} units billed on this invoice`), "", " key")}
    </div>
    <p class="cap label-recon">${tip("recon", "Reconstructed")} from historical records using the engine's rule, not recorded eligibility evaluations or results the agents received · <button type="button" class="lnk" data-open="history">Full history</button></p></div>
    <p class="hist-note" data-row="check">The invoice was ${CHK.short} units short at the original check, when only the first receipt was on file, and ${pre.short} units short later, when both receipts and both other invoices had been posted.</p>
    <aside class="illus"><p class="lab">An illustration, not something the experiment measured</p>
      <p>A finance reviewer reading the SFT report sees its receipts, the other active invoice and its calculation, but nothing that accounts for the canceled ${unitAdj(c.quantity)} invoice. To see why it was left out, the reviewer would have to return to the records.</p></aside>
    <p>The system holds the cancellation (${esc(c.id)}, revision ${c.version}) whichever report cites it.</p>
    <p class="links"><button type="button" class="lnk" data-go="4">Revisit the coverage reconciliation</button></p></section>`;
  requestAnimationFrame(() => fitTiles("#reports"));
}

/* ---------- Rendering and navigation ---------- */
function render() {
  const turn = isTurn(step);
  hideTip();
  $("#zones").hidden = !turn;
  $("#reports").hidden = turn;
  $("#take").textContent = TAKE[step];
  $("#lede").innerHTML = LEDE[step]();
  $("#lede").hidden = !$("#lede").innerHTML;
  renderTrace();
  renderDoc();
  if (turn) {
    const e = ev(step);
    renderAgent(e);
    renderDetail(e);
    renderFront(e);
  } else { $("#screen").innerHTML = ""; $("#calc").hidden = true; $("#calc").innerHTML = ""; $("#head").classList.remove("with-calc"); renderReports(); }
  renderNav();
  renderMore();
  history.replaceState(null, "", isTurn(step) ? `#turn-${step}` : `#reports-${REPORTS.indexOf(step) + 1}`);
  document.title = `${isTurn(step) ? `Step ${step}, ${STEP_WORD[step]}.` : `Reports, ${REPORT_WORD[step]}${/[?.]$/.test(REPORT_WORD[step]) ? "" : "."}`} A blocked invoice, replayed`;
}
function go(s, focusId) {
  step = s;
  noteOpen = false;
  $(".trace").classList.remove("open");
  $("#trace-toggle").setAttribute("aria-expanded", "false");
  render();
  window.scrollTo({ top: 0 });
  if (focusId) { const el = document.getElementById(focusId); if (el && !el.disabled) el.focus({ preventScroll: true }); }
}
function forward() {
  if (isTurn(step)) return go(step < LAST ? step + 1 : "r1", "next");
  const i = REPORTS.indexOf(step);
  return go(i < REPORTS.length - 1 ? REPORTS[i + 1] : 1, "next");
}
function backward() {
  if (isTurn(step)) return step > 1 && go(step - 1, "back");
  const i = REPORTS.indexOf(step);
  return go(i > 0 ? REPORTS[i - 1] : LAST, "back");
}
function askReports() {
  if (!isTurn(step) || step === LAST) return go("r1");
  open("Skip to the reports?", `<p>This shows how the two runs differ. The walkthrough reaches the reports after the release, at step 6.</p>
    <p class="links"><button type="button" class="small primary" id="skip-yes">Skip to the reports</button><button type="button" class="small" id="skip-no">Stay on step ${step}</button></p>`);
}

/* ---------- Inspectors ---------- */
const overlay = $("#overlay");
let opener = null;
function open(title, html, wide = false) {
  hideTip();
  opener = document.activeElement;
  $("#overlay-title").textContent = title;
  $("#overlay-body").innerHTML = html;
  overlay.classList.toggle("wide", wide);
  if (!overlay.open) overlay.showModal();
}
overlay.addEventListener("close", () => { hideTip(); if (opener && document.contains(opener)) opener.focus(); });
$("#overlay-close").addEventListener("click", () => overlay.close());
overlay.addEventListener("click", (x) => {
  if (x.target === overlay) return overlay.close();
  if (x.target.id === "skip-yes") { overlay.close(); go("r1"); }
  if (x.target.id === "skip-no") overlay.close();
  const b = x.target.closest("[data-editrun]");
  if (b) editor(b.dataset.editrun, D.edit.original_masks[b.dataset.editrun]);
  const o = x.target.closest("button[data-open]");
  if (o) OPEN[o.dataset.open]();
});
overlay.addEventListener("change", (x) => {
  const b = x.target.closest("input[data-edit]");
  if (!b) return;
  const run = $("#overlay-body").dataset.run, j = +b.dataset.edit, m = $("#overlay-body").dataset.mask;
  editor(run, m.slice(0, j) + (b.checked ? "1" : "0") + m.slice(j + 1), j);
});
function pageFrame(caption) {
  return `<p class="cap">${caption}</p><div class="full-ui"><iframe sandbox="allow-same-origin" tabindex="-1" inert style="width:${VW}px;height:1200px"></iframe></div>`;
}
function mountFrame(html) {
  const box = $("#overlay-body .full-ui"), fr = box.querySelector("iframe");
  fr.addEventListener("load", () => {
    const doc = fr.contentDocument;
    const h = Math.max(...[...doc.querySelectorAll("main, nav, header")].map((x) => x.getBoundingClientRect().bottom)) + 24;
    const s = Math.min(1, box.clientWidth / VW);
    fr.style.height = `${h}px`;
    fr.style.transform = `scale(${s})`;
    box.style.height = `${h * s}px`;
  });
  fr.srcdoc = html;
}
const turnOf = () => isTurn(step) ? step : LAST;
const ACTIVE_POLICY = "Neither agent opened the Active policy page, which workflow rule 1 asks for. In this case it did not affect the outcome: available coverage equals the invoice quantity exactly, and the invoice-vs-receipt rule fails only when the invoice quantity is greater than available coverage. A quantity tolerance, which this policy has disabled, could only allow more.";
const ITEM_NOTE = `The goods are identified here only by their PO line, ${CTX.po_line}. The item name and the ordered quantity are on the Purchase order screen, which the agent did not open.`;
function hypo() {
  const h = X.verification.hypothetical;
  return `<p class="cap">Checked on a separate replay, not part of either recording (the recorded calls 1 to 3, then a click on Release invoice): the system refused with "${esc(h.message)}" and the invoice stayed on hold.</p>`;
}
const DETAIL = {
  1: () => `<p>The Invoice screen is the first response the agent received, at ${nb(TURNS[0].clock)}. It shows the invoice, its one line and five stored comparison results, all evaluated at ${nb(CHK.at)}. Four passed. Invoice vs receipt, a blocking comparison, failed, so the invoice is not eligible and is on hold. The invoice and its line, as the system shows them, are under Full screen.</p><p>${ITEM_NOTE}</p><p>${ACTIVE_POLICY}</p>`,
  2: () => `<p>Invoices on PO line lists every invoice on this invoice's PO line, this one included. ${COV.other_active.map((o) => `${o.id} (${o.quantity} units) is active, so it counts against the receipts.`).join(" ")} ${COV.cancelled.map((c) => `${c.id} (${c.quantity} units) was canceled at ${nb(c.cancelled_at)}, before the start of the agent's investigation, so under workflow rule 2 it does not count.`).join(" ")} Active here means not canceled, under the simulated rule; it says nothing about payment.</p>
      <p>The screen does not show the PO line's ID. The build confirms with the engine that both other invoices are on ${CTX.po_line}.</p>`,
  3: () => `<p>Receipt history lists the receipts posted on the PO line: ${COV.receipts.map((r) => `${r.id}, ${r.quantity} units, posted ${nb(r.posted_at)}`).join("; ")}. Only ${CHK.on_file.join(", ")} had been posted when the original check ran at ${nb(CHK.at)}, and neither other invoice had been posted yet. So at that time ${CHK.available} units were available against ${CTX.quantity} invoiced: ${CHK.short} short. The stored check was correct for the records at that time.</p>
      <p>That figure is reconstructed from the posting times the agent received. The build confirms it with the engine's own view of the records at that time and the engine's own coverage rule. Posting is when a receipt was recorded, not necessarily when the goods arrived. The 80 units posted in total is not yet available coverage: the other active invoice still has to be deducted.</p>`,
  4: () => `<p>Available coverage is the posted receipts on the PO line minus every other active invoice on it; canceled invoices do not count. ${COV.receipts.map((r) => r.quantity).join(" + ")} ${MINUS} ${COV.other_active.map((o) => o.quantity).join(` ${MINUS} `)} = ${COV.available} units available, and the invoice is for ${CTX.quantity} EA.</p>
      <p>The available coverage, the invoice quantity and the excluded canceled invoice come from the calculator's result; the receipt and invoice identities from the screens received at steps 2 and 3; the original-check figures are reconstructed. The invoice's stored eligibility has not been re-evaluated since ${nb(CHK.at)}. The calculator is a tool, not a screen: running it changed only the business time on the page.</p>
      <p><b>${esc(X.rule4.title)}.</b> ${esc(X.rule4.text)}</p>${hypo()}`,
  5: () => `<p>The agent clicked Reprocess invoice; the system re-evaluated the invoice's stored checks on the current records and stored a new version of the invoice (Rev ${VERS[1].version}) and of each comparison result. Eligibility changed from not eligible to eligible. The invoice state did not change: the invoice is still on hold. Release is a separate action.</p>
      <p>No receipt or invoice on the PO line changed during the run, so the recheck used the same records the calculator read at step 4. Coverage was already 63 units. The Case actions panel the agent clicked is under Full screen.</p>`,
  6: () => `<p>The agent clicked Release invoice. The system changed the invoice state from on hold to released and stored Rev ${VERS[2].version}. Eligibility did not change. The system accepted the release because the latest reprocess had found the invoice eligible and no record had changed since (workflow rule 4). The system has no payment action and no paid state.</p>${hypo()}`,
};
function callDetails(n) {
  const a = STEPS[n - 1].actions[0];
  if (a.tool === "finish") return `<p>The agent then called <code>finish</code> with its report. The reports are compared in the Reports step.</p>`;
  if (a.tool === "coverage") return `<dl class="kv"><dt>Tool</dt><dd><code>coverage</code></dd><dt>Arguments</dt><dd><code>${esc(JSON.stringify(a.arguments))}</code></dd></dl>`;
  return `<dl class="kv"><dt>Tool</dt><dd><code>click</code></dd><dt>Arguments</dt><dd><code>${esc(JSON.stringify(a.arguments))}</code></dd><dt>Control</dt><dd>${esc(a.control.name)} (${esc(a.control.role)})</dd></dl>
    <p class="cap"><code>${esc(a.arguments.element_id)}</code> is the page's internal identifier for this control, taken from observation ${esc(TURNS[n - 1].observation_id)}, the latest page the agent had received.</p>`;
}
const OPEN = {
  ui: () => {
    const n = turnOf();
    open(isTurn(step) ? `System screen at step ${n}` : "Final system screen, after the release", pageFrame(`The simulated system's interface ${isTurn(step) ? "at this point in the run" : `at ${nb(TURNS[LAST - 1].clock)}, after the release (step ${LAST})`}, rendered by the application's own code from the same state. The model worked through structured tool calls and responses, not through this visual interface.`), true);
    mountFrame(X.pages[TURNS[n - 1].page_index]);
  },
  exact: () => {
    if (isTurn(step)) return open(`Exact response at step ${step}`, `<p class="cap">Exactly what the model received at step ${step}, unchanged.</p><pre class="raw">${esc(STEPS[step - 1].received_raw)}</pre>`);
    OPEN.finish();
  },
  finish: () => open("Exact finish calls and their results", RUNS.map((r) => {
    const s = D.runs[r].steps;
    return `<h3>${MODEL[r]}</h3><p class="cap">The call, as filed</p><pre class="raw">${esc(JSON.stringify(s[s.length - 2].actions[0].arguments, null, 2))}</pre>
      <p class="cap">The system's response</p><pre class="raw">${esc(s[s.length - 1].received_raw)}</pre>`;
  }).join(""), true),
  notes: () => {
    const n = turnOf(), N = W.notes, inRep = !isTurn(step);
    open("Recorded notes", `<p class="cap">Each note is the text the model generated in an assistant message, before that message's tool call: the message's <code>content</code> field in the stored evaluation record. The notes are identical in the two runs, at the same message positions.${inRep ? "" : ` Notes after step ${n} are not shown yet.`}</p>
      <table><thead><tr><th>Step</th><th>Message</th><th>Recorded note, verbatim</th></tr></thead><tbody>
      ${N.where.filter((w) => w.step <= n).map((w) => `<tr><td>${w.step}</td><td>${w.message}</td><td>${esc(STEPS[w.step - 1].note)}</td></tr>`).join("")}</tbody></table>
      <p class="cap">Each note is also, word for word, what the template that wrote the scripted training demonstrations produces for the same conversation; this case was not among those demonstrations. A note records what the model wrote. It does not show how the model reached its decision.</p>
      ${inRep ? `<p class="cap">Stored records: ${RUNS.map((r) => `${MODEL[r]}, <code>${esc(N.sources[r].path)}</code>${N.sources[r].line ? ` line ${N.sources[r].line}` : ""}`).join("; ")}. Template: <code>${esc(N.template)}</code>.</p>` : ""}`, true);
  },
  details: () => {
    if (!isTurn(step)) {
      return open("Required evidence", `<p>Required evidence for a release, as the grader checked it on each replayed run:</p>
        <table><thead><tr><th>Required item</th><th>Record</th><th>Field</th><th>SFT model</th><th>GRPO model</th></tr></thead><tbody>
        ${W.required_evidence.sft.map((x, i) => `<tr><td>${esc(x.what)}</td><td>${esc(x.record_id)}</td><td>${esc(x.field)}</td><td>${yesNo(x.satisfied)}</td><td>${yesNo(W.required_evidence.grpo[i].satisfied)}</td></tr>`).join("")}</tbody></table>
        <p class="cap">Grader flag on the SFT run: <code>${esc(D.runs.sft.verdict.critical.join(", "))}</code>. The GRPO run has none.</p>`);
    }
    open(`Step ${step} details`, `<h3>What happened</h3>${DETAIL[step]()}<h3>The next recorded call</h3>${callDetails(step)}
      <p class="cap">The recorded note is the text of message ${W.notes.where[step - 1].message}, written after the response and before this call. <button type="button" class="lnk" data-open="notes">Recorded notes</button></p>
      <p class="cap">Step ${step} of ${LAST} · response received ${nb(TURNS[step - 1].clock)} · current page: ${esc(pageTitle(TURNS[step - 1].page_index))}</p>`);
  },
  sources: () => {
    const n = turnOf(), C = W.comparisons, later = n >= C.now_turn;
    const recs = [...COV.receipts, ...COV.other_active, ...COV.cancelled].filter((r) => r.seen.turn <= n);
    const vs = VERS.filter((v) => v.version <= TURNS[n - 1].system_invoice.version);
    open(isTurn(step) ? "Records so far" : "Records", `<p class="cap">Every business record the agent has received${isTurn(step) ? " so far" : ""}, where it came from, and its times.</p>
      <table><thead><tr><th>Record</th><th>Received</th><th>Times</th></tr></thead><tbody>
        <tr><td>${esc(CTX.invoice)}, line ${esc(CTX.invoice_line)}</td><td>Invoice, step 1</td><td>posted ${nb(TURNS[0].system_invoice.posted_at)}, evaluated ${nb(CHK.at)}</td></tr>
        ${recs.map((r) => `<tr><td>${esc(r.id)}</td><td>${esc(src(r.seen))}</td><td>posted ${nb(r.posted_at)}${r.cancelled_at ? `; cancelled ${nb(r.cancelled_at)}` : ""}</td></tr>`).join("")}
      </tbody></table>
      <h3>Stored comparison results</h3>
      <p class="cap">As the agent received them${later ? `: at step ${C.then_turn} and again after the reprocess at step ${C.now_turn}` : ` at step ${C.then_turn}`}. A blocking comparison that fails keeps the invoice not eligible; an informational one does not.</p>
      <table><thead><tr><th>Record</th><th>Comparison</th><th>Effect</th><th>Evaluated ${nb(C.then[0].evaluated_at)}</th>${later ? `<th>Evaluated ${nb(C.now[0].evaluated_at)}</th>` : ""}</tr></thead><tbody>
      ${C.then.map((c, i) => `<tr><td>${esc(c.id)}</td><td>${esc(c.label)}</td><td>${esc(c.effect)}</td><td>${chip(c.result)} Rev ${c.version}</td>${later ? `<td>${chip(C.now[i].result)} Rev ${C.now[i].version}</td>` : ""}</tr>`).join("")}</tbody></table>
      <h3>The invoice's stored versions up to step ${n}</h3>
      <table><thead><tr><th>Rev</th><th>Stored</th><th>Eligibility</th><th>Invoice state</th></tr></thead><tbody>${vs.map((v) => `<tr><td>${v.version}</td><td>${v.made_by ? `${esc(v.made_by)}, called ${nb(v.at)}` : "on record at the start of the agent's investigation"}</td><td>${esc(L.eligibility[v.eligibility])}, evaluated ${nb(v.evaluated_at)}</td><td>${esc(L.state[v.state])} (system label: ${esc(L.system_state[v.state])})</td></tr>`).join("")}</tbody></table>`, true);
  },
  instructions: () => {
    open("Rules and policy", `<p class="cap">The workflow rules and report requirements are part of the instructions both agents received before step 1. They are also on the system's Workflow rules and Report requirements pages.</p>
      <h3>Workflow rules</h3><ol class="rules">${W.rules.workflow.map((r) => `<li><b>${esc(r.title.replace(/^\d+\.\s*/, ""))}.</b> ${esc(r.text)}</li>`).join("")}</ol>
      <h3>Report requirements</h3><ol class="rules">${W.rules.report.map((r) => `<li><b>${esc(r.title.replace(/^\d+\.\s*/, ""))}.</b> ${esc(r.text)}</li>`).join("")}</ol>
      <h3>Active policy</h3><p>${ACTIVE_POLICY}</p>
      <div class="exception" data-exception="separate replay: Active policy page">${pageFrame(`<b>${esc(W.policy_page.label)}.</b> The Active policy page as the system shows it, from a separate replay that clicks its link at the start (${nb(W.policy_page.clock)}). Neither agent opened it.`)}</div>`, true);
    mountFrame(W.policy_page.html);
  },
  key: () => open("Key", `<dl class="kv">
      <dt>EA</dt><dd>Each: the records' unit for individual units, shown on this page as "units".</dd>
      <dt>D1, D0, D‑1 to D‑4</dt><dd>How the records write business days. Investigation day 1 is D1. D1 is the first business day of the investigation, D0 the previous business day, and D‑1, D‑2, D‑3 and D‑4 are two, three, four and five business days before D1. A business day runs from 09:00 to 17:00.</dd>
      <dt>Purchase order line</dt><dd>One line of the purchase order (PO line in the records). Receipts and invoices on the same purchase order line are matched against each other.</dd>
      <dt>Posted</dt><dd>When a receipt was recorded in the system, not necessarily when the goods arrived.</dd>
      <dt>Available coverage</dt><dd>The posted receipt quantity available to support this invoice after accounting for other active invoices on the same purchase order line. Canceled invoices do not count.</dd>
      <dt>Stored check</dt><dd>A comparison result stored on the invoice when it was evaluated. A blocking comparison that fails makes the invoice not eligible.</dd>
      <dt>Latest matching check</dt><dd>The result of the invoice's most recent stored matching evaluation (the records' eligibility): Passed means eligible for release.</dd>
      <dt>Invoice status</dt><dd>On hold (system label: Posted, blocked) until a release; then Released (Posted, released). Separate from the latest matching check.</dd>
      <dt>Reprocess</dt><dd>Rerun the matching checks using the current records.</dd>
      <dt>Release</dt><dd>Remove the invoice's hold. It is not payment.</dd>
      <dt>Revision</dt><dd>The individual record's revision number (Rev in the records), distinct from the overall system state version.</dd>
      <dt>On the screens</dt><dd>A light tint marks a record the agent read there; a light red tint marks the failed check. A brief yellow highlight marks a value an action changed.</dd>
      <dt>Key columns</dt><dd>On a phone, a summary of the system's screen with only its key columns; Full screen shows the screen itself.</dd></dl>`),
  checks: () => {
    const aboutReports = (c) => /\b(sft|grpo)\b|report|regraded|recordings?\b|both replays|differing message/i.test(c.check);
    const list = isTurn(step) ? X.verification.checks.filter((c) => !aboutReports(c)) : X.verification.checks;
    const held = X.verification.checks.length - list.length;
    open("How this exhibit was checked", `<p class="cap">Every check the build ran on the recorded replay. Any failure stops the build. Three things on the page do not come from the recorded investigation, and each is labelled where it appears: the reconstructed coverage history (Reports), the Active policy page (from a separate replay), and the refused early release (from a separate replay).</p>
      ${held ? `<p class="cap">${held} further checks concern the two recorded runs and their reports. They are listed from the Reports step.</p>` : ""}
      <ul class="checks">${list.map((c) => `<li>${c.ok ? "✓" : "✗"} ${esc(c.check)}</li>`).join("")}</ul>`, true);
  },
  history: () => open("Full reconstructed history", `<div class="exception" data-exception="reconstructed history"><p class="cap"><b>Reconstructed</b> from the historical records using the engine's own view of past records and its coverage rule. Only the first row was an evaluation the system performed; none of these is a result either agent received.</p>
      <table><thead><tr><th>When</th><th>Event</th><th>Available coverage</th><th>Against ${CTX.quantity} invoiced</th></tr></thead><tbody>
      ${W.history.map((h) => `<tr><td>${nb(h.at)}</td><td>${esc(h.event)}${h.evaluated ? " (the system evaluated the invoice here: Fail)" : ""}</td><td>${h.available} EA</td><td>${h.short ? `${h.short} short` : "covered"}</td></tr>`).join("")}</tbody></table>
      <p class="cap">All of this happened before the start of the agent's investigation, at D1 09:00. Coverage did not rise steadily: it reached 63 only after the cancellation.</p></div>`),
  editor: () => editor("sft", editMask ?? D.edit.original_masks.sft),
};
function editor(run, mask, focusIndex) {
  const v = editVerdict(run, mask), edited = mask !== D.edit.original_masks[run];
  open("Edit a copy of a report", `<p class="cap">A visitor-modified copy, graded by the paper's grader. Not a new model run; the filed reports stay unchanged.</p>
    <p class="links">${RUNS.map((r) => `<button type="button" class="small" data-editrun="${r}" aria-pressed="${r === run}">Copy of the ${MODEL[r]}'s report</button>`).join("")}</p>
    <ul class="picks one">${ITEMS.map((it, j) => `<li><label class="pick"><input type="checkbox" data-edit="${j}"${mask[j] === "1" ? " checked" : ""}><span>${itemLabel(it)}</span></label></li>`).join("")}</ul>
    <p class="eyebrow">${edited ? "Edited copy, not model output" : `Unedited: the ${MODEL[run]}'s report as filed`}</p>
    <table><tbody>${lines(v).map(([k, b]) => `<tr><th scope="row">${k}</th><td>${yesNo(b)}</td></tr>`).join("")}</tbody></table>`);
  $("#overlay-body").dataset.run = run;
  $("#overlay-body").dataset.mask = mask;
  if (run === "sft") { editMask = mask; if (step === "r1") renderReports(); }
  if (focusIndex !== undefined) { const b = $(`#overlay-body input[data-edit="${focusIndex}"]`); if (b) b.focus(); }
}

document.addEventListener("click", (x) => {
  const b = x.target.closest("button");
  if (!b || b.closest("dialog") || b.dataset.tip) return;
  if (b.id === "next") forward();
  else if (b.id === "back") backward();
  else if (b.id === "add-cite" || b.id === "undo-cite") {
    editMask = b.id === "add-cite" ? editMask.slice(0, missingIndex) + "1" + editMask.slice(missingIndex + 1) : D.edit.original_masks.sft;
    renderReports();
    $(b.id === "add-cite" ? "#undo-cite" : "#add-cite").focus({ preventScroll: true });
  }
  else if (b.dataset.go === "reports") askReports();
  else if (b.id === "note-toggle") { noteOpen = !noteOpen; renderAgent(ev(step)); $("#note-toggle").focus(); }
  else if (b.dataset.go) go(+b.dataset.go);
  else if (b.id === "trace-toggle") { const o = $(".trace").classList.toggle("open"); b.setAttribute("aria-expanded", String(o)); }
  else if (b.dataset.open) OPEN[b.dataset.open]();
});
document.addEventListener("keydown", (x) => {
  if (overlay.open || x.altKey || x.metaKey || x.ctrlKey || x.target.closest("input, textarea")) return;
  if (x.key === "ArrowRight" && step !== LAST) forward();
  if (x.key === "ArrowLeft") backward();
});
let resizeTimer;
window.addEventListener("resize", () => {
  hideTip();
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (isTurn(step)) { layoutFront(ev(step)); fitTiles(); } else fitTiles("#reports"); }, 80);
});

/* Start: a step link opens that step; a reports link opens step 1 and asks first */
const startHash = location.hash, hm = startHash.match(/^#turn-(\d)$/);
step = hm && +hm[1] >= 1 && +hm[1] <= LAST ? +hm[1] : 1;
render();
if (/^#reports/.test(startHash)) askReports();
