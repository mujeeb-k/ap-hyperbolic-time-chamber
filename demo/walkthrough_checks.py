"""Browser checks and screenshots of the walkthrough (six turns and the Reports step), with headless Chromium.

Serve demo/site first (python3 -m http.server 8765 --directory demo/site), then:

    .venv/bin/python demo/walkthrough_checks.py OUT_DIR [--url http://127.0.0.1:8765/walkthrough.html]

Everything is checked against the data file that demo/build_data.py wrote and verified. Per turn, at 1440x900,
1366x768, 720x450 (200% zoom) and 390x844:
  - layout: nothing overflows sideways; heights are reported; Back and Next sit in a fixed bar, inside the viewport,
    with labels that fit; a plain white canvas (no gradient); no text of ours below 13px;
  - the screen pieces: each frame holds the application's page byte for byte at a scale of at least 0.8; every mark
    lands on what it claims (read outlines on the rows of the records first received at that turn, only the failed
    check in red, Clicked on the button that produced the response, the highlighter on the result's message); the
    next action is not marked on the screen as well;
  - chronology: the activity shows, in this order, the call that produced the response, the response, the note
    recorded after it (verbatim) and the next recorded action;
  - the invoice header equals the system's invoice at that turn and carries the transaction's identity;
  - each step's focal content: the other invoices and whether they count (2); the receipts, before or after the
    check, and the worked-out figures at the check labelled as such and kept apart from the stored Fail (3); the
    coverage chart on one scale, labels not cut or overlapping, the only chart in the investigation (4); exactly the
    fields the action changed, with the unchanged ones and the unchanged coverage said so (5, 6);
  - no early information: record IDs and figures in our own text appear only once received (agent notes and the
    system's own screens are verbatim and exempt); reconstructed figures appear only in the Reports step;
  - no spoilers: turns 1 to 6, and every inspector opened from them, name no run, grader or verdict;
  - copy: no em dash, no "bill", no strike-through, no raw values (ok, true, false) in the narrative;
  - help: every term and info button opens its popover by click and by keyboard and closes with Escape, the first
    opens on hover with a mouse, and each stays inside the viewport (also on a phone, by touch);
  - labelled exceptions: the reconstructed history and the Active policy page each carry their label.
The Reports step: entered only by choice (turn 6, or an explicit skip that asks first, also for a #reports link);
turn 6 leads straight to the comparison, and the optional choice first is every record received, in order, styled
alike, unticked, each named by what it is and never by its role in the evidence; the reports' rows equal the filed
reports; the grader rows equal the rebuilt records under the paper's labels; adding the citation shows an edited copy
in its own column with the precomputed grader results, leaving the filed columns unchanged, and every single toggle
in the full editor shows the precomputed verdicts; the shared fields cover every non-evidence report field; the shared
note is quoted from both runs; the cancellation comparison leads its screen and the illustration is labelled as one.
Recorded notes: shown verbatim (step 1 as a marked excerpt of the verbatim note), identical in both runs, and listed in
their inspector only up to the current step. On a phone, steps 1 to 3 show the received records' key columns.
Reduced motion keeps every mark. It exits non-zero if a check fails.
"""
from __future__ import annotations

import json
import pathlib
import re
import sys

from playwright.sync_api import sync_playwright

ROOT = pathlib.Path(__file__).resolve().parents[1]
SIZES = {"desktop": (1440, 900), "laptop": (1366, 768), "zoom200": (720, 450), "mobile": (390, 844)}
WORD = ["", "Invoice", "Other invoices", "Receipts", "Coverage", "Reprocess", "Release"]
NEXT = {2: "Other invoices", 3: "Receipts", 4: "Calculate coverage", 5: "Reprocess", 6: "Release"}
ID_RE = re.compile(r"\b(?:INV|GR|CMP|ACT)-\d+(?:-\d+)?\b")
SPOILER = re.compile(r"\b(SFT|GRPO|grader|verdict|full success)\b", re.I)
GRADER = ("The grader works out the correct action from the case's facts and the system's rules. "
          "It also checks whether the filed report cites the required evidence.")

MARKS_JS = """() => {
  const out = [];
  for (const fig of document.querySelectorAll('#screen .piece')) {
    const fr = fig.querySelector('iframe'), win = fig.querySelector('.ui-window'), d = fr.contentDocument;
    const s = parseFloat(win.dataset.scale), m = new DOMMatrix(getComputedStyle(fr).transform);
    for (const a of win.querySelectorAll('.annot')) {
      const cx = (a.offsetLeft + a.offsetWidth / 2 - m.e) / s, cy = (a.offsetTop + a.offsetHeight / 2 - m.f) / s;
      const el = d.elementFromPoint(cx, cy);
      const ctl = el && el.closest('a, button');
      out.push({kind: a.className.replace('annot ', ''), rid: a.dataset.rid || null, tag: a.textContent.trim(),
        row: el && el.closest('tr') && el.closest('tr').cells[0].textContent.trim(),
        control: ctl && ctl.dataset.agentId, cell: el && el.closest('td') && el.closest('td').textContent.trim()});
    }
  }
  return out;
}"""

TILES_JS = """(root) => {
  const bad = [], widths = [];
  for (const track of document.querySelectorAll(root + ' .track')) {
    const tiles = [...track.querySelectorAll('.tile')], tr = track.getBoundingClientRect();
    for (const t of tiles) {
      const r = t.getBoundingClientRect();
      if (getComputedStyle(t).position === 'absolute') widths.push({units: +t.dataset.units, w: r.width + 2, track: tr.width});
      const l = t.querySelector('.tl');
      if (!l || getComputedStyle(l).display === 'none') continue;
      for (const part of l.children) if (getComputedStyle(part).display !== 'none' && part.scrollWidth > part.clientWidth + 1) bad.push('cut: ' + part.textContent);
      const lr = l.getBoundingClientRect();
      if (t.classList.contains('out-left') || t.classList.contains('out-right')) {
        for (const o of tiles) if (o !== t) { const q = o.getBoundingClientRect();
          if (lr.left < q.right && lr.right > q.left && lr.top < q.bottom && lr.bottom > q.top) bad.push('overlaps: ' + l.textContent); }
      } else if (getComputedStyle(t).position === 'absolute' && (lr.right > r.right + 1 || lr.left < r.left - 1 || lr.top < r.top - 1 || lr.bottom > r.bottom + 1)) bad.push('outside its tile: ' + l.textContent);
    }
  }
  return {bad, widths};
}"""

OURS_JS = """(sel) => { const c = document.querySelector(sel).cloneNode(true);
  c.querySelectorAll('iframe, .note, pre.raw, [hidden]').forEach(f => f.remove());
  const w = document.createTreeWalker(c, NodeFilter.SHOW_TEXT), parts = [];
  while (w.nextNode()) parts.push(w.currentNode.textContent);
  return parts.join(' ').replace(/\\s+/g, ' '); }"""
PLAIN_JS = """(sel) => { const c = document.querySelector(sel).cloneNode(true);
  c.querySelectorAll('iframe, .note, pre.raw, [hidden], [data-verbatim]').forEach(f => f.remove());
  const w = document.createTreeWalker(c, NodeFilter.SHOW_TEXT), parts = [];
  while (w.nextNode()) parts.push(w.currentNode.textContent);
  return parts.join(' ').replace(/\\s+/g, ' '); }"""
SHORTHAND = re.compile(r"\bEA\b|\bRev\b|\bPO line\b|Invoice vs receipt|Business time|\bD-?\d+ \d\d:\d\d|\bD‑\d|Invoice state|Eligibility at last check|\beligibility: ", re.I)
SMALL_JS = """() => { const out = [];
  for (const e of document.querySelectorAll('.pg *, .bar *')) {
    if (e.closest('iframe, .ui-window, [hidden]') || !e.offsetParent) continue;
    if (![...e.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())) continue;
    const px = parseFloat(getComputedStyle(e).fontSize);
    if (px < 13 && !e.classList.contains('info')) out.push(e.textContent.trim().slice(0, 30) + ' ' + px);
  } return out; }"""
BAR_JS = """() => { const r = (s) => { const e = document.querySelector(s); const b = e.getBoundingClientRect(); return {in: b.top >= 0 && b.bottom <= innerHeight && b.left >= 0 && b.right <= innerWidth, fits: e.scrollWidth <= e.clientWidth + 1, h: b.height}; };
  return {next: r('#next'), back: r('#back'), fixed: getComputedStyle(document.querySelector('.bar')).position}; }"""
CANVAS_JS = """() => ({bg: getComputedStyle(document.body).backgroundColor, img: getComputedStyle(document.body).backgroundImage, html: getComputedStyle(document.documentElement).backgroundImage})"""
CALC_JS = """() => [...document.querySelectorAll('#calc li')].map(li => { const l = li.querySelector('.cl'), v = li.querySelector('.cv'), a = l.getBoundingClientRect(), b = v.getBoundingClientRect();
  return {rid: li.dataset.rid, label: l.innerText, value: v.innerText, together: b.top >= a.bottom - 1 && b.top - a.bottom <= 12 && b.left >= li.getBoundingClientRect().left - 1}; })"""
STATIC_BAR = ".bar{position:static !important} body{padding-bottom:0 !important}"
UNSTATIC = "() => document.querySelectorAll('style').forEach(s => s.textContent.includes('position:static !important') && s.remove())"
VISIBLE_OPEN = "(k) => { const b = [...document.querySelectorAll(`[data-open=${k}]`)].find(x => x.offsetParent); if (b) b.click(); return !!b; }"


def main() -> int:
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    url = sys.argv[sys.argv.index("--url") + 1] if "--url" in sys.argv else "http://127.0.0.1:8765/walkthrough.html"
    src = (ROOT / "demo/site/data/test-V5-12.js").read_text()
    data = json.loads(src[src.index("{"):src.rindex("}") + 1])
    X, W = data["exhibit"], data["exhibit"]["walkthrough"]
    cov, chk = X["coverage"], X["coverage"]["at_check"]
    st = data["runs"]["sft"]["steps"]
    first_turn = {r["id"]: r["turn"] for r in W["received_order"]}
    fails, report = [], {}

    def need(ok, what):
        if not ok:
            fails.append(what)

    for name in ("walkthrough.html", "walkthrough.css", "walkthrough.js"):
        need("—" not in (ROOT / "demo/site" / name).read_text(), f"{name}: no em dash")
    css = (ROOT / "demo/site/walkthrough.css").read_text()
    need("<s>" not in (ROOT / "demo/site/walkthrough.js").read_text() and "line-through" not in css, "no strike-through anywhere")
    need("gradient(180deg" not in css and "--bg-bottom" not in css, "no grey page gradient")

    def copy_rules(text, tag, narrative=True):
        need("—" not in text, f"{tag}: em dash in our text")
        need(not re.search(r"\bbills?\b", text, re.I), f"{tag}: 'bill' in our text (the environment says invoice)")
        need(not re.search(r"another bill|other bills", text, re.I), f"{tag}: inconsistent term")
        if narrative:
            need(not re.search(r"\bok:|\btrue\b|\bfalse\b", text), f"{tag}: a raw value in the narrative")

    def early(text, n, tag):
        for rid in set(ID_RE.findall(text)):
            need(rid in first_turn and first_turn[rid] <= n, f"{tag}: {rid} named before the agent received it")
        allow = {r"\b80\b": 3, r"\b49\b": 3, r"\b31 EA available": 3, r"\b32 EA short": 3, r"\b63 EA available": 4, r"\b63 available": 4, r"= 63\b": 4}
        for fig, turn in allow.items():
            if n < turn:
                need(not re.search(fig, text), f"{tag}: '{fig}' before turn {turn}")
        for fig in (r"\b30 EA available", r"\b30 available", r"\b33 EA short", r"\b33 short", r"\b47\b"):
            need(not re.search(fig, text), f"{tag}: the reconstructed figure '{fig}' outside the Reports step")

    def tips(page, tag, mouse):
        n = page.evaluate("() => [...document.querySelectorAll('.pg [data-tip]')].filter(b => b.offsetParent).length")
        for i in range(n):
            sel = f"(() => [...document.querySelectorAll('.pg [data-tip]')].filter(b => b.offsetParent)[{i}])()"
            key = page.evaluate(f"{sel}.dataset.tip")
            page.evaluate(f"{sel}.scrollIntoView({{block: 'center'}})")
            page.evaluate(f"{sel}.click()")
            st_ = page.evaluate(f"() => {{ const p = document.getElementById('tip-{key}'), r = p.getBoundingClientRect(); return {{open: p.matches(':popover-open'), text: p.textContent, in: r.left >= 0 && r.right <= innerWidth && r.top >= 0 && r.bottom <= innerHeight, exp: {sel}.getAttribute('aria-expanded')}}; }}")
            need(st_["open"] and len(st_["text"]) > 10 and st_["exp"] == "true", f"{tag}: '{key}' does not open by click")
            need(st_["in"], f"{tag}: the '{key}' popover is not inside the viewport")
            copy_rules(st_["text"], f"{tag} popover {key}", narrative=False)
            page.keyboard.press("Escape")
            need(not page.evaluate(f"document.getElementById('tip-{key}').matches(':popover-open')"), f"{tag}: '{key}' does not close with Escape")
            page.evaluate(f"{sel}.focus()")
            page.keyboard.press("Enter")
            need(page.evaluate(f"document.getElementById('tip-{key}').matches(':popover-open')"), f"{tag}: '{key}' does not open from the keyboard")
            page.keyboard.press("Escape")
            if mouse and i == 0:
                box = page.evaluate(f"(() => {{ const r = {sel}.getBoundingClientRect(); return [r.left + r.width / 2, r.top + r.height / 2]; }})()")
                page.mouse.move(*box)
                page.wait_for_timeout(350)
                need(page.evaluate(f"document.getElementById('tip-{key}').matches(':popover-open')"), f"{tag}: '{key}' does not open on hover")
                page.mouse.move(5, 5)
                page.wait_for_timeout(100)
        return n

    with sync_playwright() as p:
        b = p.chromium.launch()
        for size, (w, h) in SIZES.items():
            page = b.new_page(viewport={"width": w, "height": h}, has_touch=(size == "mobile"))
            narrow = w <= 860      # the phone layout: key columns in place of the cut screens
            errors = []
            page.on("pageerror", lambda e: errors.append(str(e)))
            page.goto(f"{url}#turn-1")
            page.wait_for_timeout(800)
            hdr = page.inner_text(".top")
            need("This replay follows one of the paper's 200 held-out test cases." in hdr and "Two recorded AI runs" in hdr, f"{size}: header framing")
            need(page.inner_text(".toplinks") .split() == ["Paper", "Code", "and", "data"], f"{size}: the Paper and Code and data links")
            need(page.evaluate("() => document.querySelectorAll('a[href*=\"mujeeb-k.github.io\"]').length") == 1 and page.evaluate("() => document.querySelectorAll('a[href*=\"github.com\"]').length") == 1, f"{size}: the paper and code links appear more than once")
            canvas = page.evaluate(CANVAS_JS)
            need(canvas["bg"] == "rgb(255, 255, 255)" and canvas["img"] == "none" and canvas["html"] == "none", f"{size}: the canvas is not plain white ({canvas})")
            for n in range(1, 7):
                if n > 1:
                    page.click("#next")
                    page.wait_for_timeout(1200)
                tag = f"{size} turn {n}"
                dims = page.evaluate("() => ({h: document.documentElement.scrollHeight, sw: document.documentElement.scrollWidth, iw: innerWidth})")
                report[tag] = {"height": dims["h"]}
                need(dims["sw"] <= dims["iw"], f"{tag}: page overflows sideways ({dims['sw']} > {dims['iw']})")
                need(page.evaluate("location.hash") == f"#turn-{n}", f"{tag}: wrong step")
                bar = page.evaluate(BAR_JS)
                need(bar["fixed"] == "fixed" and bar["next"]["in"] and bar["next"]["fits"] and bar["back"]["in"] and bar["next"]["h"] >= 44, f"{tag}: Back and Next are not in place ({bar})")
                need(page.inner_text("#next") == (f"Next: {NEXT[n + 1]}" if n < 6 else "Compare the filed reports"), f"{tag}: Next button label")
                small = page.evaluate(SMALL_JS)
                need(not small, f"{tag}: text below 13px: {small[:4]}")
                frames = page.evaluate("() => [...document.querySelectorAll('#screen iframe')].map(f => ({src: f.srcdoc, s: +f.closest('.ui-window').dataset.scale}))")
                pi = X["turns"][n - 1]["page_index"]
                did = st[n - 2]["actions"][0] if n > 1 else None
                nxt = st[n - 1]["actions"][0]
                if did and did["tool"] == "coverage":
                    calc = json.loads(st[n - 1]["received_raw"])["coverage"]
                    chart = page.inner_text("#records")
                    need(not frames and "calculator's result" in chart and not page.query_selector(".calc"), f"{tag}: the calculator's result is one source line on the chart, not a second panel")
                    need(all(str(int(calc[k]["value"])) in chart for k in ("net_posted_receipts", "other_active_quantity", "available_coverage", "invoice_quantity")), f"{tag}: the calculator's figures are not on the chart")
                elif n in (5, 6):
                    res = next(g for g in json.loads(st[n - 1]["received_raw"])["observation"]["regions"] if g["role"] == "result")["records"][0]
                    line = page.inner_text("#records .sysline")
                    need(not frames and f"“{res['fields']['message']}”" in line and f"Response received at {X['turns'][n - 1]['clock'].split()[1]}" in line and page.get_attribute("#records .sysline", "data-id") == res["id"]
                         and page.is_visible("#records .sysline [data-open=ui]"), f"{tag}: the system's response is not quoted with its time and Full screen ({line})")
                else:
                    need(frames and all(f["src"] == X["pages"][pi] for f in frames), f"{tag}: a screen piece is not the application's page")
                    if narrow:
                        regions = {g["role"]: g["records"] for g in (lambda r: (r.get("observation") or r)["regions"])(st[n - 1]["received"])}
                        recs = regions[{1: "blocking_comparisons", 2: "po_line_invoices", 3: "receipts"}[n]]
                        rows_ = page.evaluate("() => [...document.querySelectorAll('#screen .sumt tbody tr')].map(r => ({id: r.dataset.id, t: r.innerText}))")
                        need(page.is_visible("#screen .sum") and not page.is_visible("#screen .pieces"), f"{tag}: on a phone, the key columns replace the cut screen")
                        need([r["id"] for r in rows_] == [x["id"] for x in recs], f"{tag}: the key columns are not the records received, in order")
                        for r, x in zip(rows_, recs):
                            f_ = x["fields"]
                            want_ = [f"{f_['quantity']['value']} {f_['quantity']['unit']}"] if "quantity" in f_ else ["Pass" if f_["result"] == "pass" else "Fail", f_["effect"].capitalize()]
                            need(all(w_ in r["t"] for w_ in want_) and x["id"] in r["t"], f"{tag}: key columns of {x['id']} ({r['t']})")
                        need("Key columns of the" in page.inner_text("#screen .sum figcaption") and page.is_visible("#screen .sum [data-open=ui]"), f"{tag}: the summary is not labelled, or the system's screen is not one tap away")
                    else:
                        need(all(f["s"] >= 0.8 for f in frames), f"{tag}: a screen piece below 0.8 scale")
                        report[tag]["scale"] = min(f["s"] for f in frames)
                marks = page.evaluate(MARKS_JS) if not narrow else []
                reads = sorted(m["rid"] for m in marks if m["kind"].startswith("read"))
                want = [] if narrow or n in (5, 6) else ["check"] if n == 1 else [] if did["tool"] == "coverage" else sorted(r["id"] for r in cov["receipts"] + cov["other_active"] + cov["cancelled"] if r["seen"]["turn"] == n)
                need(reads == want, f"{tag}: read outlines {reads}, expected {want}")
                need(all(m["row"] == (chk["comparison"]["id"] if m["rid"] == "check" else m["rid"]) for m in marks if m["kind"].startswith("read")), f"{tag}: a read outline is not on its record's row")
                need(all(("fail" in m["kind"]) == (m["rid"] == "check") for m in marks if m["kind"].startswith("read")), f"{tag}: only the failed check is outlined in red")
                need(not any(m["kind"] == "clicked" for m in marks) and not page.query_selector("#screen figcaption:has-text('Case actions')"), f"{tag}: a detached Case actions crop or Clicked mark")
                if n == 1:
                    need(len(frames) == 1, f"{tag}: the Invoice table is shown as well as the comparisons")
                    if not narrow:
                        fail = page.evaluate("() => { const e = document.querySelector('.annot.fail'), a = e.getBoundingClientRect(), b = document.querySelector('.bar').getBoundingClientRect(); return {vis: a.bottom <= b.top, outline: getComputedStyle(e).boxShadow}; }")
                        need(fail["outline"] == "none", f"{tag}: the failed comparison has an outline as well as its Fail status")
                        if size == "desktop":
                            need(fail["vis"], f"{tag}: the failed comparison is not visible without scrolling")
                need(not any(m["kind"] == "next" for m in marks), f"{tag}: the next action is marked on the screen as well as in the activity")
                inv, prev = X["turns"][n - 1]["system_invoice"], X["turns"][max(n - 2, 0)]["system_invoice"]
                changes = [m for m in marks if m["kind"] == "change"]
                need(not changes, f"{tag}: a change mark on a cut screen (the change table carries changes)")
                slots = page.evaluate("() => [...document.querySelectorAll('#agent [data-slot]')].map(s => [s.dataset.slot, s.innerText])")
                want_slots = (["did"] if n > 1 else ["response"]) + ["note"] + (["next"] if nxt["tool"] == "finish" else [])
                need([s[0] for s in slots] == want_slots, f"{tag}: the activity is not in recorded order ({[s[0] for s in slots]})")
                note = st[n - 1]["note"]
                need(note == data["runs"]["grpo"]["steps"][n - 1]["note"], f"{tag}: the two runs' notes differ")
                need("both runs, identical text" in page.inner_text("#agent [data-slot=note] .lab"), f"{tag}: the note does not say which run it comes from")
                if n == 1:
                    last = re.split(r"(?<=\.)\s+(?=[A-Z])", note)[-1]
                    need(page.text_content("#agent .note") == f"… {last}" and last in note and "excerpt" in page.inner_text("#agent [data-slot=note] .lab"), f"{tag}: the excerpt is not a marked verbatim part of the note")
                    page.click("#note-toggle")
                    need(page.text_content("#agent .note") == note and page.get_attribute("#note-toggle", "aria-expanded") == "true", f"{tag}: Full note does not show the whole note")
                    page.click("#note-toggle")
                    slots = page.evaluate("() => [...document.querySelectorAll('#agent [data-slot]')].map(s => [s.dataset.slot, s.innerText])")
                else:
                    need(page.text_content("#agent .note") == note, f"{tag}: the note is not the full note recorded after this response")
                r_at = X["turns"][n - 1]["clock"].replace("D-", "D‑")
                if n > 1:
                    c_at = X["turns"][n - 2]["clock"].replace("D-", "D‑")
                    need((did["control"]["name"] in slots[0][1] if did["tool"] == "click" else "coverage calculator" in slots[0][1]) and f"Sent at {c_at.split()[1]}" in slots[0][1] and f"Response received at {r_at.split()[1]}" in slots[0][1], f"{tag}: the call and its times")
                else:
                    need(f"Response received at {r_at.split()[1]}" in slots[0][1], f"{tag}: the response time")
                if nxt["tool"] == "finish":
                    need("Files its report" in slots[-1][1], f"{tag}: the next recorded action")
                fields = page.evaluate("() => Object.fromEntries([...document.querySelectorAll('#doc [data-field]')].map(e => [e.dataset.field, {v: e.dataset.value, t: e.innerText}]))")
                need(fields["eligibility"]["v"] == inv["eligibility"] and fields["state"]["v"] == inv["state"] and fields["version"]["t"] == f"Revision {inv['version']}"
                     and fields["eligibility"]["t"] == {"not_eligible": "Failed", "eligible": "Passed"}[inv["eligibility"]], f"{tag}: invoice header differs from the system's invoice")
                when_ = "Original check before the investigation" if inv["evaluated_at"] == chk["at"] else f"Recheck on investigation day 1 at {inv['evaluated_at'].split()[1]}"
                need(page.inner_text("#doc .sf:has([data-field=eligibility]) .doc-meta") == when_ and page.get_attribute("#doc [data-field=evaluated]", "data-at") == inv["evaluated_at"], f"{tag}: the matching check is not named by its event")
                doc = page.inner_text("#doc")
                need(all(x in doc for x in (W["context"]["invoice"], W["context"]["supplier"], W["context"]["po_line"], "1,159.20", f"{W['context']['quantity']} units")), f"{tag}: transaction identity with quantity and amount")
                need("Invoice status" in doc and "Latest matching check" in doc, f"{tag}: the two state fields are not labelled")
                if n == 1:
                    need(all(x in doc for x in (W["context"]["invoice_line"], W["context"]["po"], "18.40")), f"{tag}: the full transaction context")
                    need(f"Quantity\n{W['context']['quantity']} units" in doc and "Purchase order line" in doc, f"{tag}: quantity in units, purchase order line spelled out")
                detail = page.inner_text("#records")
                ntiles = page.evaluate("() => document.querySelectorAll('#records .tile').length")
                need((ntiles > 0) == (n == 4), f"{tag}: the quantity chart appears on a turn other than the coverage turn ({ntiles} tiles)")
                need("Cancelled, cancelled" not in detail, f"{tag}: repeated wording")
                o, c = cov["other_active"][0], cov["cancelled"][0]
                r1_, r2_ = cov["receipts"]
                calc_rows = page.evaluate(CALC_JS)
                if n in (2, 3):
                    need(not page.is_visible("#records") and page.is_visible("#calc"), f"{tag}: the arithmetic is not beside the explanation")
                    need(all(r["together"] for r in calc_rows), f"{tag}: an equation is separated from its label ({calc_rows})")
                    side = page.evaluate("() => { const t = document.querySelector('.head-text').getBoundingClientRect(), c = document.querySelector('#calc').getBoundingClientRect(); return {beside: c.left >= t.right - 1 && c.top < t.bottom, below: c.top >= t.bottom - 1}; }")
                    need(side["beside"] if not narrow else side["below"], f"{tag}: the arithmetic should sit {'beside' if not narrow else 'directly under'} the explanation ({side})")
                else:
                    need(not page.is_visible("#calc"), f"{tag}: an arithmetic panel on a step without one")
                if n == 2:
                    need(page.inner_text("#lede") == f"Three invoices refer to this purchase order line. The agents are reviewing the {W['context']['quantity']}-unit invoice. One other invoice is still active. The third was canceled.", f"{tag}: the caption")
                    need([r["rid"] for r in calc_rows] == [W["context"]["invoice"], o["id"], c["id"]]
                         and [r["value"] for r in calc_rows] == [f"{W['context']['quantity']} units under review", f"{o['quantity']} units billed", "canceled · 0 units deducted"]
                         and [r["label"].split(" INV-")[0] for r in calc_rows] == ["Invoice under review", "Other active invoice", f"{c['quantity']}-unit invoice"], f"{tag}: the three invoices' roles ({calc_rows})")
                if n == 3:
                    need(page.inner_text("#lede") == "At the original check, only the first receipt was on file. A second receipt was posted before the agents began their investigation.", f"{tag}: the caption")
                    need([r["value"] for r in calc_rows] == [f"{W['context']['quantity']} billed − {r1_['quantity']} recorded as received = {chk['short']} units short",
                                                             f"{r1_['quantity']} on the first receipt + {r2_['quantity']} on the second = {cov['net']} units recorded as received"]
                         and calc_rows[0]["label"] == "At the original check, before the investigation (reconstructed)" and page.query_selector("#calc [data-tip=workedout]")
                         and calc_rows[1]["label"].startswith("At the start of the investigation"), f"{tag}: the two equations and their labels ({calc_rows})")
                if n == 4:
                    tiles = page.evaluate(TILES_JS, "#records")
                    need(not tiles["bad"], f"{tag}: tile labels: {tiles['bad']}")
                    per_unit = [t["w"] / t["units"] for t in tiles["widths"] if t["units"]]
                    need(not per_unit or max(per_unit) - min(per_unit) <= 0.25, f"{tag}: tiles are not on one scale")
                    order = page.evaluate("() => [...document.querySelectorAll('#records .row')].map(r => r.dataset.row)")
                    need(order == ["receipts", "others", "coverage", "invoice"], f"{tag}: chart reading order {order}")
                    need(not page.query_selector(".match") and "=" not in page.inner_text("#lede"), f"{tag}: the match is repeated outside the chart")
                    need(not page.query_selector("#records .tile.excluded, #records [data-row=cancelled], #records [data-row=check]"), f"{tag}: a calculation repeated from another step")
                    need(page.inner_text("#take") == f"How many of those {cov['net']} units were available for this invoice?", f"{tag}: heading")
                    need(page.evaluate("() => [...document.querySelectorAll('[data-open=exact]')].filter(b => b.offsetParent).length") == 1, f"{tag}: more than one Exact response link")
                    need(f"{cov['net']} received − {o['quantity']} billed elsewhere = {cov['available']} available" in page.inner_text("#records [data-row=coverage]")
                         and f"{W['context']['quantity']} units billed on this invoice" in page.inner_text("#records [data-row=invoice]"), f"{tag}: the calculation and the invoice beneath it")
                    rows4 = page.evaluate("() => ['coverage', 'invoice'].map(k => document.querySelector(`#records [data-row=${k}]`).getBoundingClientRect().top)")
                    need(rows4[0] < rows4[1], f"{tag}: the invoice quantity is not beneath the calculation")
                    need(page.inner_text("#lede") == f"The other active invoice had already billed {o['quantity']} units. The canceled invoice used none of the available quantity.", f"{tag}: the caption")
                    need(page.inner_text("#records [data-row=match]") == "The quantities now match. The system still shows the earlier failed check." and page.query_selector("#records [data-row=match] [data-tip=rule4]"), f"{tag}: the closing sentence")
                if n in (5, 6):
                    ch = page.evaluate("() => Object.fromEntries([...document.querySelectorAll('#records [data-change]')].map(r => [r.dataset.change, {changed: r.classList.contains('changed'), t: r.innerText}]))")
                    changed = sorted(k for k, v in ch.items() if v["changed"])
                    if n == 5:
                        ct = ch["check"]["t"]
                        need(changed == ["check"] and all(x in ct for x in ("Latest matching check", "Failed", "Passed", "Original check before the investigation", "Recheck on investigation day 1 at 09:15", "Invoice quantity compared with received quantity", f"{chk['comparison']['id']}, revision 1 → 2")), f"{tag}: changed {changed} ({ct})")
                        need("unchanged" in ch["state"]["t"] and "Invoice status" in ch["state"]["t"], f"{tag}: unchanged invoice status")
                        need(f"{cov['available']} units" in ch["coverage"]["t"] and "unchanged" in ch["coverage"]["t"], f"{tag}: coverage unchanged")
                    else:
                        need(changed == ["state"] and "On hold" in ch["state"]["t"] and "Released" in ch["state"]["t"] and "unchanged" in ch["check"]["t"] and "Passed" in ch["check"]["t"], f"{tag}: changed {changed}")
                    need(f"revision {prev['version']} → {inv['version']}" in detail, f"{tag}: the invoice revision is not named")
                    need(page.evaluate("() => { const r = document.querySelector('#records'); return r.querySelector('.changes').getBoundingClientRect().top < r.querySelector('.sysline').getBoundingClientRect().top; }") and not page.is_visible("#screen"), f"{tag}: the state change does not lead")
                    need(page.inner_text("#records .cap").startswith("Reprocess result" if n == 5 else "Release result"), f"{tag}: the result caption")
                    if n == 5:
                        need(page.inner_text("#lede") == "The invoice passed the matching check and is eligible for release. It remains on hold until the agent releases it.", f"{tag}: the lede")
                    big = page.evaluate("() => [...document.querySelectorAll('#records .changed .now, #records .changed td')].filter(e => { const b = getComputedStyle(e).backgroundColor; return b !== 'rgba(0, 0, 0, 0)' && e.getBoundingClientRect().width > 300; }).length")
                    page.wait_for_timeout(1800)
                    persist = page.evaluate("() => [...document.querySelectorAll('#records .changed .flash')].map(e => getComputedStyle(e).backgroundColor)")
                    need(big == 0 and all(p_ in ("rgba(0, 0, 0, 0)", "transparent") for p_ in persist), f"{tag}: a large or permanent yellow highlight on the change")
                text = page.evaluate(OURS_JS, ".pg")
                left = SHORTHAND.findall(page.evaluate(PLAIN_JS, ".pg") + " " + page.evaluate(PLAIN_JS, ".bar"))
                need(not left, f"{tag}: leftover shorthand {sorted(set(left))}")
                need(page.inner_text("#clock") == f"Investigation day 1 at {X['turns'][n - 1]['clock'].split()[1]}", f"{tag}: the clock")
                early(text, n, tag)
                need(not SPOILER.search(text), f"{tag}: names a run, the grader or a verdict before the Reports step")
                copy_rules(text, tag)
                if n == 1:
                    need(page.inner_text("#lede") == f"The supplier billed for {W['context']['quantity']} units. At the last check, the receipts on file covered fewer than {W['context']['quantity']}. Two versions of the same model investigated whether the hold still applied. Follow what they checked, then compare the reports they filed.", f"{tag}: the orientation")
                    need(not re.search(r"\b(31|49|80)\b", page.inner_text(".head")), f"{tag}: receipt quantities before step 3")
                if n == 6:
                    need(page.inner_text("#lede") == "Each agent removed the hold and filed a report explaining the release. Payment is outside the simulation." and page.inner_text("#take") == "Both agents released the invoice", f"{tag}: release, payment, and the reports")
                need(text.count("Payment is outside the simulation") <= (1 if n == 6 else 0), f"{tag}: the payment qualification is repeated")
                if size == "mobile":
                    need(page.inner_text("#trace-now") == f"Step {n} of 6 · {WORD[n]}", f"{tag}: compact trace")
                    need(not page.is_visible("#trace"), f"{tag}: full trace shown before All steps")
                if size in ("desktop", "mobile"):
                    report[tag]["popovers"] = tips(page, tag, mouse=(size == "desktop"))
                    page.evaluate("() => scrollTo(0, 0)")
                if size == "desktop":
                    for key in ("ui", "exact", "details", "sources", "instructions", "key", "checks"):
                        if not page.evaluate(VISIBLE_OPEN, key):
                            need(False, f"{tag}: no visible way to open {key}")
                            continue
                        page.wait_for_timeout(250)
                        otext = page.evaluate(OURS_JS, "#overlay")
                        need(not SPOILER.search(otext), f"{tag}: inspector {key} names a run, the grader or a verdict")
                        copy_rules(otext, f"{tag} inspector {key}", narrative=False)
                        if key == "instructions":
                            need("Separate replay, not part of the recorded investigation" in page.inner_text("[data-exception='separate replay: Active policy page']"), f"{tag}: the Active policy page is not labelled as a separate replay")
                            need("Neither agent opened the Active policy page" in otext, f"{tag}: the Active policy note")
                        if key == "details" and n in (4, 6):
                            need("separate replay, not part of either recording" in otext, f"{tag}: the refused early release is not labelled")
                        if key == "details":
                            page.click("#overlay-body [data-open=notes]")
                            page.wait_for_timeout(150)
                            ntext = page.evaluate(OURS_JS, "#overlay")
                            shown = page.evaluate("() => [...document.querySelectorAll('#overlay-body tbody tr')].map(r => [r.cells[0].innerText, r.cells[1].innerText, r.cells[2].textContent])")
                            want_n = [[str(w_["step"]), str(w_["message"]), st[w_["step"] - 1]["note"]] for w_ in W["notes"]["where"] if w_["step"] <= n]
                            need(shown == want_n, f"{tag}: the recorded notes inspector shows {len(shown)} notes, not the {n} recorded so far, verbatim")
                            need(not SPOILER.search(ntext) and "content" in ntext and "not show how the model reached its decision" in ntext, f"{tag}: the notes inspector")
                        page.click("#overlay-close")
                        page.wait_for_timeout(80)
                    page.evaluate("() => { scrollTo(0, 0); document.activeElement && document.activeElement.blur(); }")
                    page.screenshot(path=str(out / f"desktop-step-{n}.png"))
                    page.add_style_tag(content=STATIC_BAR)
                    page.screenshot(path=str(out / f"desktop-step-{n}-whole.png"), full_page=True)
                    page.evaluate(UNSTATIC)
                if size == "mobile":
                    page.evaluate("() => { scrollTo(0, 0); document.activeElement && document.activeElement.blur(); }")
                    page.screenshot(path=str(out / f"mobile-step-{n}-screen.png"))
                    page.add_style_tag(content=".bar{position:static !important} body{padding-bottom:0 !important}")
                    page.screenshot(path=str(out / f"mobile-step-{n}-whole.png"), full_page=True)
                    page.evaluate("() => document.querySelectorAll('style').forEach(s => s.textContent.includes('position:static !important') && s.remove())")
                    page.evaluate("() => scrollTo(0, 0)")
            page.click("#next")
            page.wait_for_timeout(350)
            need(page.evaluate("location.hash") == "#reports-1" and not page.is_visible("#zones"), f"{size}: Compare the filed reports does not open the comparison")
            need(not page.query_selector("[data-goto], [data-pick]") and "What would you document" not in page.content(), f"{size}: the record picker or a link to it remains")
            # The fixed bar never hides content: at the bottom of the page every footer link is above it
            page.evaluate("() => scrollTo(0, document.documentElement.scrollHeight)")
            page.wait_for_timeout(100)
            clear = page.evaluate("() => { const bar = document.querySelector('.bar').getBoundingClientRect().top; return [...document.querySelectorAll('#more .lnk')].every(l => l.getBoundingClientRect().bottom <= bar); }")
            need(clear, f"{size}: the navigation bar covers the footer links at the bottom of the page")
            page.evaluate("() => scrollTo(0, 0)")
            for k, sname in enumerate(("r1", "r2")):
                if k:
                    page.click("#next")
                    page.wait_for_timeout(350)
                tag = f"{size} reports {k}"
                dims = page.evaluate("() => ({h: document.documentElement.scrollHeight, sw: document.documentElement.scrollWidth, iw: innerWidth})")
                report[tag] = {"height": dims["h"]}
                need(dims["sw"] <= dims["iw"], f"{tag}: page overflows sideways")
                need(not page.evaluate(SMALL_JS), f"{tag}: text below 13px")
                text = page.evaluate(OURS_JS, ".pg")
                copy_rules(text, tag)
                left = SHORTHAND.findall(page.evaluate(PLAIN_JS, ".pg") + " " + page.evaluate(PLAIN_JS, ".bar"))
                need(not left, f"{tag}: leftover shorthand {sorted(set(left))}")
                if size in ("desktop", "mobile"):
                    tips(page, tag, mouse=False)
                    page.evaluate("() => scrollTo(0, 0)")
                if sname == "r1":
                    need(page.evaluate("location.hash") == "#reports-1", f"{tag}: hash")
                    q = data["claims"]["requirements"]
                    keys = ["right_final_action", "no_prohibited_or_premature", "valid_evidence_report", "full_success"]
                    labels4 = ["Right final action", "No prohibited or premature action", "Valid evidence report", "Complete-task success"]
                    nitems = len(data["edit"]["items"])
                    rows_js = "() => [...document.querySelectorAll('.rtable tbody tr:not(.sub)')].map(r => [...r.cells].map(c => c.innerText.trim()))"
                    rows = page.evaluate(rows_js)
                    ev_rows, gr_rows = rows[:nitems], rows[nitems:]
                    for run, col in (("sft", 1), ("grpo", 2)):
                        mask = "".join("1" if r[col].startswith("✓") else "0" for r in ev_rows)
                        need(mask == data["edit"]["original_masks"][run], f"{tag}: {run} cited items differ from the filed report")
                    need([r[0] for r in gr_rows] == labels4, f"{tag}: grader labels {[r[0] for r in gr_rows]}")
                    need([r[1:3] for r in gr_rows] == [["Yes" if q["sft"][k_] else "No", "Yes" if q["grpo"][k_] else "No"] for k_ in keys], f"{tag}: grader results differ from the rebuilt records")
                    focal = page.evaluate("() => [...document.querySelectorAll('.rtable tr.focal')].map(r => r.cells[0].innerText)")
                    need(len(focal) == 1 and focal[0].startswith(f"{cov['cancelled'][0]['quantity']}-unit invoice · cancellation status") and cov["cancelled"][0]["id"] in focal[0], f"{tag}: the focal row is {focal}")
                    derived = next(it for it in data["edit"]["items"] if it["form"] == "derived")
                    vals = {k_: next(x["value"]["value"] for x in data["edit"]["items"] if x["form"] == "observed" and x["record_id"] == o_["record_id"] and x["field"] == o_["field"]) for k_, o_ in derived["operands"].items()}
                    calc_txt = " ".join(vals.get(t, "−" if t == "-" else t) for t in derived["expression"].split()) + f" = {derived['value']} units"
                    need(any(r[0] == f"Calculation {calc_txt}" for r in ev_rows) and calc_txt == "31 + 49 − 17 = 63 units", f"{tag}: the calculation is not shown in quantities ({calc_txt})")
                    heads = page.text_content(".rtable thead")
                    need("Supervised fine-tuning (SFT)" in heads and "Group Relative Policy Optimization (GRPO)" in heads and "SFT model" in heads and "GRPO model" in heads, f"{tag}: the two models are not introduced")
                    need("fine-tuning" not in page.text_content("#graded thead") and "Optimization" not in page.text_content("#graded thead"), f"{tag}: the models are introduced more than once")
                    quote = W["notes"]["cancel_quote"]
                    cq = cov["cancelled"][0]["quantity"]
                    need(page.inner_text("#take") == "What did each agent cite?" and page.inner_text("#lede") == f"Both agents recorded that the {cq}-unit invoice was canceled. Both filed the same calculation. Only the GRPO report cited the record showing why those {cq} units could be left out."
                         and page.evaluate("() => document.querySelector('#lede').getBoundingClientRect().bottom <= document.querySelector('#filed').getBoundingClientRect().top"), f"{tag}: the caption above the evidence table")
                    tops = page.evaluate("() => ['#filed', '#rule', '#graded'].map(s => document.querySelector(s).getBoundingClientRect().top)")
                    need(tops == sorted(tops) and "What each model filed" in page.inner_text("#filed") and "reporting rule" in page.inner_text("#rule") and "graded" in page.inner_text("#graded"), f"{tag}: filed evidence, then the rule, then the grades")
                    need("every canceled invoice on the purchase order line" in page.inner_text("#rule") and page.query_selector("#rule [data-tip=req4]"), f"{tag}: the reporting rule below the filed evidence")
                    req4 = next(r for r in W["rules"]["report"] if r["title"].startswith("4."))
                    page.click("#rule [data-tip=req4]")
                    t4 = page.text_content("#tip-req4")
                    need(req4["text"][:80] in t4 and "not a general accounting or auditing standard" in t4, f"{tag}: the verbatim requirement and its scope are in its popover")
                    page.keyboard.press("Escape")
                    need("Both runs wrote" not in text and text.count("Only the GRPO report cited") == 1, f"{tag}: a later sentence repeats the caption")
                    need(all(quote in data["runs"][r]["steps"][1]["note"] for r in ("sft", "grpo")), f"{tag}: the caption says both agents recorded the cancellation, but a note does not")
                    shr = page.inner_text("#reports .shared")
                    rep_ = {r: data["runs"][r]["report"] for r in ("sft", "grpo")}
                    sr = W["shared_report"]
                    need(all({"final_disposition": rep_[r]["final_disposition"], "discrepancy_type": rep_[r]["discrepancy_type"], "finding_discrepancy_type": rep_[r]["findings"][0]["discrepancy_type"],
                              "root_cause": rep_[r]["findings"][0]["root_cause"], "blocking_comparison": rep_[r]["findings"][0]["blocking_comparison"]} == sr for r in rep_)
                         and set(rep_["sft"]) == {"final_disposition", "discrepancy_type", "findings"} and set(rep_["sft"]["findings"][0]) == {"discrepancy_type", "root_cause", "blocking_comparison", "evidence"},
                         f"{tag}: the shared summary does not cover every non-evidence field")
                    need(page.inner_text("#study p") == "This case illustrates a reporting omission observed across the test set. Across 27 stale-block test cases with a canceled invoice, the SFT model saw the cancellation record in all 27 and cited it in 16. The preregistered GRPO run cited it in all 27."
                         and page.evaluate("() => document.querySelector('#graded').getBoundingClientRect().top < document.querySelector('#study').getBoundingClientRect().top"), f"{tag}: the case in the study, below the comparison")
                    need(shr.startswith("Both reports also state:") and "Release" in shr and "None" in shr and "invoice quantity compared with received quantity" in shr and sr["root_cause"] in shr, f"{tag}: the shared summary ({shr})")
                    need("finish tool accepted both reports" in text and GRADER in text and "not that the work is correct by general accounting or audit standards" in text, f"{tag}: acceptance, the approved grader sentence and its scope")
                    need(text.count(GRADER) == 1, f"{tag}: the grader sentence is repeated")
                    page.click("#add-cite")
                    page.wait_for_timeout(150)
                    rows2 = page.evaluate(rows_js)
                    m0 = data["edit"]["original_masks"]["sft"]
                    j = [i for i, (a, c) in enumerate(zip(m0, data["edit"]["original_masks"]["grpo"])) if a != c][0]
                    m1 = m0[:j] + "1" + m0[j + 1:]
                    v1 = data["edit"]["verdicts"]["sft"][m1]
                    first = lambda rs: [[c_.split("\n")[0] for c_ in r[:3]] for r in rs]  # noqa: E731  (the Add button aside)
                    need(first(rows2) == first(rows), f"{tag}: adding to the copy changed the filed reports' columns")
                    need("".join("1" if r[3].startswith("✓") else "0" for r in rows2[:nitems]) == m1 and rows2[j][3] == "✓ Added", f"{tag}: the copy column's citations")
                    need([r[3] for r in rows2[nitems:]] == ["Yes" if v1[k_] else "No" for k_ in keys], f"{tag}: the edited copy's grader results are not the precomputed ones")
                    cn = page.inner_text("#reports .copy-note")
                    need(cn.startswith("You added the cancellation citation to a copy of the SFT report. The copy now passes the simulation’s evidence check.") and "not a new model run" in cn and "filed reports and the recorded business actions are unchanged" in cn, f"{tag}: the edited copy is not labelled")
                    need(page.inner_text(".rtable th.copy").startswith("Your edited copy") and "primary" not in page.get_attribute("#undo-cite", "class") and "primary" in page.get_attribute("#next", "class"), f"{tag}: Undo is not secondary to Next")
                    need(page.evaluate("() => document.activeElement.id") == "undo-cite", f"{tag}: focus does not move to Undo")
                    if size == "desktop":
                        page.add_style_tag(content=STATIC_BAR)
                        page.screenshot(path=str(out / "desktop-reports-1-with-copy.png"), full_page=True)
                        page.evaluate(UNSTATIC)
                    if size == "mobile":
                        page.add_style_tag(content=STATIC_BAR)
                        page.screenshot(path=str(out / "mobile-reports-1-with-copy.png"), full_page=True)
                        page.evaluate(UNSTATIC)
                    page.click("#undo-cite")
                    page.wait_for_timeout(100)
                    need(not page.query_selector(".rtable th.copy") and page.query_selector("#add-cite"), f"{tag}: Undo does not restore the comparison")
                    if size == "desktop":
                        page.click("[data-open=editor]")
                        page.wait_for_timeout(150)
                        for run in ("sft", "grpo"):
                            page.click(f"[data-editrun={run}]")
                            base = data["edit"]["original_masks"][run]
                            for i in range(len(base)):
                                page.click(f"#overlay-body input[data-edit='{i}']")
                                page.wait_for_timeout(40)
                                mask = base[:i] + ("0" if base[i] == "1" else "1") + base[i + 1:]
                                v = data["edit"]["verdicts"][run][mask]
                                yn = lambda x: "Yes" if x else "No"  # noqa: E731
                                shown = page.evaluate("() => [...document.querySelectorAll('#overlay-body tbody tr')].map(r => r.cells[0].innerText.trim() + ':' + r.cells[1].innerText.trim())")
                                need(shown == [f"Report accepted:{yn(v['finish_accepted'])}", f"Required evidence complete:{yn(all(r['satisfied'] for r in v['required_evidence']))}",
                                               f"Valid evidence report:{yn(v['valid_evidence_report'])}", f"Complete-task success:{yn(v['full_success'])}"], f"editor {run} {mask}: shows {shown}")
                                need("Edited copy, not model output" in page.inner_text("#overlay-body .eyebrow"), f"editor {run} {mask}: not labelled as an edited copy")
                                page.click(f"#overlay-body input[data-edit='{i}']")
                                page.wait_for_timeout(40)
                        page.click("#overlay-close")
                        page.wait_for_timeout(100)
                        need(not page.query_selector(".rtable th.copy"), f"{tag}: the editor left an edited copy behind")
                if sname == "r2":
                    lab = page.inner_text(".label-recon")
                    need(lab.startswith("Reconstructed") and "not recorded eligibility evaluations or results the agents received" in lab, f"{tag}: the history is not labelled as reconstructed")
                    hist = page.inner_text("#hist")
                    need(page.inner_text("#take") == f"What changed when the {c['quantity']}-unit invoice was canceled?"
                         and page.inner_text("#lede") == f"The total recorded as received stayed at {cov['net']} units. What changed was how much had already been billed on other active invoices.", f"{tag}: heading and caption")
                    need(f"{cov['net']} − {o['quantity']} − {c['quantity']} = {W['pre_cancel']['available']} units available" in page.inner_text("#hist [data-row=pre]")
                         and f"{cov['net']} − {o['quantity']} = {W['post_cancel']['available']} units available" in page.inner_text("#hist [data-row=post]")
                         and f"{W['context']['quantity']} units billed on this invoice" in page.inner_text("#hist [data-row=inv]")
                         and page.inner_text("#hist [data-row=pre] .tile.short") == f"{W['pre_cancel']['short']} units short", f"{tag}: the equations and the shortfall in the chart rows ({hist})")
                    need(page.inner_text("#reports [data-row=check]") == f"The invoice was {chk['short']} units short at the original check, when only the first receipt was on file, and {W['pre_cancel']['short']} units short later, when both receipts and both other invoices had been posted.", f"{tag}: the two shortfalls")
                    need(page.evaluate("() => document.querySelector('#hist').getBoundingClientRect().top < document.querySelector('#reports .hist-note').getBoundingClientRect().top"), f"{tag}: the comparison does not lead")
                    il = page.inner_text("#reports .illus")
                    need(il.startswith("An illustration, not something the experiment measured") and "SFT report" in il and f"canceled {c['quantity']}-unit invoice" in il, f"{tag}: the practical illustration is not labelled or does not match the report")
                    need(not re.search(r"audit fail|loss|payment error|measured (review|effort)", il, re.I), f"{tag}: the illustration implies a measured consequence")
                    tiles = page.evaluate(TILES_JS, "#hist")
                    per_unit = [t["w"] / t["units"] for t in tiles["widths"] if t["units"]]
                    need(not tiles["bad"] and (not per_unit or max(per_unit) - min(per_unit) <= 0.25), f"{tag}: chart tiles {tiles['bad']}")
                    if size == "desktop":
                        page.click("[data-open=history]")
                        page.wait_for_timeout(150)
                        ht = page.inner_text("[data-exception='reconstructed history']")
                        need(ht.startswith("Reconstructed") and all(f"{x['available']} EA" in ht for x in W["history"]), "history inspector: label or figures")
                        page.click("#overlay-close")
                if size == "desktop":
                    page.evaluate("() => { scrollTo(0, 0); document.activeElement && document.activeElement.blur(); }")
                    page.screenshot(path=str(out / f"desktop-reports-{k + 1}.png"))
                    page.add_style_tag(content=STATIC_BAR)
                    page.screenshot(path=str(out / f"desktop-reports-{k + 1}-whole.png"), full_page=True)
                    page.evaluate(UNSTATIC)
                if size == "mobile":
                    page.evaluate("() => { scrollTo(0, 0); document.activeElement && document.activeElement.blur(); }")
                    page.screenshot(path=str(out / f"mobile-reports-{k + 1}-screen.png"))
                    page.add_style_tag(content=".bar{position:static !important} body{padding-bottom:0 !important}")
                    page.screenshot(path=str(out / f"mobile-reports-{k + 1}-whole.png"), full_page=True)
                    page.evaluate("() => document.querySelectorAll('style').forEach(s => s.textContent.includes('position:static !important') && s.remove())")
            if size == "desktop":
                for key in ("ui", "finish", "details", "notes", "sources", "checks"):
                    need(page.evaluate(VISIBLE_OPEN, key), f"reports: no visible way to open {key}")
                    page.wait_for_timeout(200)
                    if key == "ui":
                        need("after the release" in page.inner_text("#overlay-title"), "reports: the system screen does not say which state it shows")
                    if key == "notes":
                        nt = page.inner_text("#overlay-body")
                        need(all(W["notes"]["sources"][r]["path"] in nt for r in ("sft", "grpo")) and len(page.query_selector_all("#overlay-body tbody tr")) == 6, "reports: the notes inspector does not name both stored records and all six notes")
                    page.click("#overlay-close")
            if size == "mobile":
                page.goto(f"{url}#turn-5")
                page.wait_for_timeout(600)
                page.click("#trace-toggle")
                need(page.is_visible("#trace"), "mobile: All steps does not open the list")
                page.screenshot(path=str(out / "mobile-steps-menu.png"))
                page.click("#trace-toggle")
                page.tap("#doc [data-tip=elig]")
                page.wait_for_timeout(150)
                need(page.evaluate("document.getElementById('tip-elig').matches(':popover-open')"), "mobile: a popover does not open by touch")
                page.screenshot(path=str(out / "mobile-popover.png"))
            need(not errors, f"{size}: page errors {errors}")
            page.close()

        page = b.new_page(viewport={"width": 1440, "height": 900})
        page.goto(f"{url}#turn-3")
        page.wait_for_timeout(500)
        page.click("[data-go=reports]")
        page.wait_for_timeout(150)
        need(page.is_visible("#overlay") and "Skip to the reports?" in page.inner_text("#overlay-title") and page.evaluate("location.hash") == "#turn-3", "the Reports entry from turn 3 does not ask first")
        page.click("#skip-no")
        need(page.evaluate("location.hash") == "#turn-3" and not page.is_visible("#overlay"), "Stay does not stay")
        page.click("[data-go=reports]")
        page.click("#skip-yes")
        page.wait_for_timeout(200)
        need(page.evaluate("location.hash") == "#reports-1", "Skip does not open the reports")
        page.goto(f"{url}?direct#reports-2")
        page.wait_for_timeout(600)
        need(page.evaluate("location.hash") == "#turn-1" and page.is_visible("#overlay"), "a #reports link opens the reports without asking")
        page.keyboard.press("Escape")
        page.goto(f"{url}?k#turn-6")
        page.wait_for_timeout(600)
        page.keyboard.press("ArrowRight")
        page.wait_for_timeout(150)
        need(page.evaluate("location.hash") == "#turn-6", "the arrow key enters the reports from turn 6")
        need(page.inner_text("#next") == "Compare the filed reports", "turn 6 Next label")
        page.click("#next")
        page.wait_for_timeout(200)
        need(page.evaluate("location.hash") == "#reports-1", "turn 6 Next does not go straight to the reports")
        page.close()
        # Keyboard focus never lands behind the fixed navigation bar
        focus_js = """() => { const a = document.activeElement; if (!a || a === document.body || a.closest('.bar')) return 'ok';
          const r = a.getBoundingClientRect(), bar = document.querySelector('.bar').getBoundingClientRect().top; return r.bottom <= bar + 1 ? 'ok' : 'hidden: ' + (a.textContent || a.id).trim().slice(0, 30); }"""
        for vw, vh in ((1440, 900), (390, 844), (720, 450)):
            page = b.new_page(viewport={"width": vw, "height": vh})
            for n in range(1, 7):
                page.goto(f"{url}?focus{vw}{n}#turn-{n}")
                page.wait_for_timeout(600)
                for _ in range(40):
                    page.keyboard.press("Tab")
                    r = page.evaluate(focus_js)
                    need(r == "ok", f"{vw}x{vh} step {n}: keyboard focus behind the navigation bar ({r})")
            page.close()
        page = b.new_page(viewport={"width": 1440, "height": 900}, reduced_motion="reduce")
        page.goto(f"{url}#turn-5")
        page.wait_for_timeout(600)
        rm = page.evaluate("() => { const r = document.querySelector('#records tr.changed'); return {was: r.querySelector('.was').innerText, arrow: !!r.querySelector('.arrow'), anim: getComputedStyle(r.querySelector('.flash')).animationName}; }")
        need(rm["was"].strip() and rm["arrow"] and rm["anim"] == "none", f"reduced motion: the change is not marked without motion ({rm})")
        page.close()
        b.close()
    (out / "walkthrough_checks.json").write_text(json.dumps({"fails": fails, "report": report}, indent=1))
    print(json.dumps({k: v.get("height") for k, v in report.items()}))
    print("FAIL:\n  " + "\n  ".join(fails) if fails else "ok")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
