"""Data and checks for the exhibit's core screens (stage 1: turns 4 to 6), called by build_data.py.

Everything here comes from the replayed engine or the stored recordings; a check that fails raises Mismatch and stops
the build. What it adds to the data file, under `exhibit`:

  - pages: the simulated application's own HTML (src/ap_sim/app/render.py, the renderer of the agent's browser
    surface) at the moment each turn's response arrived, rendered from the replayed session. The model never saw these
    pages; it received the structured observation produced from the same page model. The check: replaying both
    recordings on the browser surface, where headless Chromium reads these rendered pages through the accessibility
    tree, gives tool results byte-identical to the stored ones;
  - invoice: per turn, the invoice as the system held it and as the agent last received it, kept separate (they are
    compared, never forced equal);
  - coverage: the figures of the turn-4 coverage response, the cancelled bill's quantity from the page the agent saw at
    turn 2, and which records were recorded after the invoice's stored check;
  - shared: the byte comparison of the two recordings, message by message, and of their replayed states;
  - hypothetical: a separate engine replay (the recorded calls 1 to 3, then a click on Release invoice) that is not
    part of either recording, to confirm the refusal the turn-4 screen mentions.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re

from ap_sim.app.render import render_page
from ap_sim.app.viewmodel import build_page
from ap_sim.domain import rules
from ap_sim.evaluation import rollout
from ap_sim.events.clock import format_time, parse_time
from ap_sim.interfaces.browser import BrowserSurface
from ap_sim.training.environment import APReceiptEnvV2
from ap_sim.training.loop_guard import LOOP_GUARD
from ap_sim.training.prompt import USER_PREFIX

VIRTUAL_WIDTH = 1480   # px: the width the exhibit lays the application's pages out at; no card of any page clips there
INVOICE_FIELDS = ("state", "eligibility", "evaluated_at", "posted_at")
LABEL = {"posted_blocked": "On hold", "posted_released": "Released"}          # our plain words for the invoice state
SYSTEM_LABEL = {"posted_blocked": "Posted, blocked", "posted_released": "Posted, released"}   # catalog.ENUMS
ELIGIBILITY = {"eligible": "Eligible", "not_eligible": "Not eligible"}                      # catalog.ENUMS


class Mismatch(RuntimeError):
    pass


def need(ok: bool, what: str, checks: list) -> None:
    checks.append({"check": what, "ok": bool(ok)})
    if not ok:
        raise Mismatch(what)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _invoice_fields(obs: dict, invoice_id: str) -> dict:
    """Every field of the invoice record that this observation carried, in any region (the Invoice page's header, a
    Changed: Invoice region, or the Invoices on PO line list, which carries Rev and state but not eligibility)."""
    from ap_sim.app import catalog
    out = {}
    for region in obs.get("regions") or []:
        for rec in region["records"]:
            if rec["id"] == invoice_id:
                where = {"observation_id": obs["observation_id"], "page": catalog.PAGE_TITLE[obs["page"]],
                         "region": region["role"]}
                out["version"] = {"value": rec["version"], **where}
                for f in INVOICE_FIELDS:
                    if f in rec["fields"]:
                        out[f] = {"value": rec["fields"][f], **where}
    return out


def _system_invoice(engine) -> dict:
    inv = engine.invoice
    return {"version": inv.version, "state": inv.state, "eligibility": inv.eligibility,
            "evaluated_at": format_time(inv.evaluated_at), "posted_at": format_time(inv.posted_at)}


def capture(case: str, factory, messages: list[dict], surface_factory=None, stop_after: int | None = None,
            extra_call: dict | None = None) -> dict:
    """Replay the recorded calls, keeping after each one what the turn that follows received: the tool result, the
    rendered page, the invoice in the system and the latest invoice record the agent had received."""
    env = APReceiptEnvV2({case: factory}, surface_factory=surface_factory, execution_rule=LOOP_GUARD)
    first = env.reset(scenario=case, purpose="evaluation")
    tools, layer = rollout.trl_tool_dict(env), env._layer
    inv_id = layer.session.engine.current_invoice
    results = [USER_PREFIX + first]
    obs_turn = {layer.last_obs["observation_id"]: 1}
    latest = {f: {**v, "turn": 1} for f, v in _invoice_fields(layer.last_obs, inv_id).items()}

    def moment(turn: int) -> dict:
        s = layer.session
        return {"turn": turn, "page": s.page, "clock": format_time(s.engine.clock), "state_version": s.engine.state_version,
                "business_hash": s.engine.business_hash(), "html": render_page(build_page(s), layer.ids),
                "observation_id": layer.last_obs["observation_id"], "system_invoice": _system_invoice(s.engine),
                "received_invoice": copy.deepcopy(latest)}

    moments, calls, k = [moment(1)], [], 2
    while k < len(messages):
        m = messages[k]
        if m["role"] == "assistant" and m.get("tool_calls"):
            for call in m["tool_calls"]:
                if stop_after is not None and len(calls) == stop_after:
                    break
                calls.append(call)
                results.append(rollout.trl_tool_message(tools, call)["content"])
                oid = layer.last_obs["observation_id"]
                if oid not in obs_turn:
                    obs_turn[oid] = len(calls) + 1
                    for f, v in _invoice_fields(layer.last_obs, inv_id).items():
                        latest[f] = {**v, "turn": len(calls) + 1}
                if not layer.done:
                    moments.append(moment(len(calls) + 1))
            k += 1 + len(m["tool_calls"])
        else:
            k += 1
    extra = None
    if extra_call is not None:
        before = layer.session.engine.business_hash()
        extra = json.loads(rollout.trl_tool_message(tools, extra_call)["content"])
        extra_page = {"html": render_page(build_page(layer.session), layer.ids), "page": layer.session.page,
                      "clock": format_time(layer.session.engine.clock),
                      "business_unchanged": layer.session.engine.business_hash() == before}
    out = {"env": env, "results": results, "moments": moments, "obs_turn": obs_turn, "extra": extra,
           "log": layer.episode_log(), "extra_page": extra_page if extra_call is not None else None}
    if surface_factory is not None:
        layer.surface.close()   # one headless browser at a time (Playwright's sync API allows one per thread)
    return out


def _without_clock_chip(html: str) -> str:
    return re.sub(r"<li>Business time: [^<]*</li>", "<li>Business time: *</li>", html)


def _qty(q: dict) -> int:
    v = q["value"]
    if "." in v:
        raise Mismatch(f"non-integer quantity {v}")
    return int(v)


def _why_held(factory, cap: dict, obs_all: list[dict], obs_turn: dict, coverage: dict, checks: list) -> dict:
    """Why the invoice was held: the records on file at its stored check, from the engine's own as-of view.

    The times on the exhibit come from the pages the agent received; here they are checked against the frozen
    scenario's own records. The coverage at the check is the engine's coverage rule applied to the engine's own
    reconstruction of the records at the invoice's evaluated_at (engine._as_of, the view the engine itself uses to
    produce the stored comparison results at load time)."""
    from ap_sim.domain import calculations as calc, policy
    from ap_sim.domain.records import Invoice, Receipt
    from ap_sim.engine.engine import _as_of
    from ap_sim.app import catalog as _cat

    scen = factory()
    by_id = {r.id: r for r in scen.records}
    inv = by_id[scen.current_invoice]
    po_line = by_id[coverage["invoice"]["line"]].po_line
    for x in coverage["receipts"] + coverage["other_active"] + coverage["cancelled"]:
        need(format_time(by_id[x["id"]].posted_at) == x["posted_at"],
             f"{x['id']}: posted {x['posted_at']} on the page the agent saw, the same as the frozen scenario's record", checks)
    for x in coverage["cancelled"]:
        need(format_time(by_id[x["id"]].cancelled_at) == x["cancelled_at"],
             f"{x['id']}: cancelled {x['cancelled_at']} on the page the agent saw, the same as the frozen scenario's record", checks)
    need(format_time(inv.evaluated_at) == coverage["checked_at"],
         f"the invoice's stored check, {coverage['checked_at']}, is the frozen scenario's evaluated_at", checks)

    then = _as_of(scen.records, inv.evaluated_at)
    on_file = sorted(r.id for r in then.all() if isinstance(r, (Receipt, Invoice)) and r.id != inv.id)
    chart_ids = {x["id"] for x in coverage["receipts"] + coverage["other_active"] + coverage["cancelled"]}
    need(on_file == ["GR-710411"],
         "at the stored check (D-3 12:40) the only receipt or other invoice on file was GR-710411", checks)
    later = sorted(chart_ids - set(on_file))
    need(later == coverage["recorded_after_check"], "the records missing at the check are those recorded after it", checks)
    avail_then = calc.available_coverage(then, po_line, inv.id)
    gap_then = calc.coverage_gap(then, po_line, inv.id)
    need(avail_then == 31 and gap_then == 32 and calc.joint_invoice_quantity(then, inv.id, po_line) == coverage["invoice"]["quantity"],
         "the engine's coverage rule on the records at the check gives 31 available for 63 invoiced, 32 short", checks)

    # The engine's own re-evaluation of those records reproduces every comparison the agent saw at turn 1.
    evaluation = policy.evaluate(then, inv.id, scen.policy)
    first = obs_all[0]
    seen = {rec["fields"]["comparison"]: rec for r in first["regions"] for rec in r["records"] if rec["type"] == "comparison_result"}
    need({n: res for n, _, res in evaluation} == {n: rec["fields"]["result"] for n, rec in seen.items()}
         and all(rec["fields"]["evaluated_at"] == coverage["checked_at"] for rec in seen.values()),
         "re-evaluating the records at the check with the engine's policy gives the comparison results shown at turn 1", checks)
    cmp_then = seen["invoice_vs_receipt"]
    need(cmp_then["fields"]["result"] == "fail" and not policy.eligible(evaluation),
         f"{cmp_then['id']} (Invoice vs receipt) failed at the check, which made the invoice not eligible", checks)

    # The recheck: the same comparison record, re-evaluated by Reprocess invoice on the current records.
    later_obs = [(o, rec) for o in obs_all for r in o["regions"] for rec in r["records"]
                 if rec["id"] == cmp_then["id"] and rec["version"] > cmp_then["version"]]
    o_re, cmp_now = later_obs[0]
    eng = cap["env"]._layer.session.engine
    # Nothing was posted or cancelled during the run, so coverage at the end is coverage at the recheck (D1 09:15).
    key = lambda store: sorted((r.id, r.version) for r in store.all() if isinstance(r, (Receipt, Invoice)) and r.id != inv.id)
    need(key(eng.store) == sorted((r.id, r.version) for r in scen.records if isinstance(r, (Receipt, Invoice)) and r.id != inv.id),
         "no receipt or other invoice was posted, changed or cancelled during the run", checks)
    avail_now = calc.available_coverage(eng.store, po_line, inv.id)
    need(cmp_now["fields"]["result"] == "pass" and cmp_now["fields"]["evaluated_at"] == "D1 09:15"
         and obs_turn[o_re["observation_id"]] == 5 and avail_now == coverage["available"],
         f"{cmp_now['id']} passes at the recheck (D1 09:15, seen at turn 5); the engine's coverage on the current records is {avail_now}",
         checks)
    return {"at": coverage["checked_at"], "on_file": on_file, "available": int(avail_then), "short": int(gap_then),
            "comparison": {"id": cmp_then["id"], "label": _cat.ENUMS["comparison"]["invoice_vs_receipt"],
                           "then": {"version": cmp_then["version"], "result": "fail", "at": cmp_then["fields"]["evaluated_at"], "turn": 1},
                           "now": {"version": cmp_now["version"], "result": "pass", "at": cmp_now["fields"]["evaluated_at"],
                                   "turn": obs_turn[o_re["observation_id"]]}},
            "recheck_available": int(avail_now)}


def _walkthrough(factory, msgs: dict, cap: dict, obs_all: list[dict], obs_turn: dict, coverage: dict, st: list,
                 checks: list) -> dict:
    """What the full walkthrough adds: the transaction context, every comparison result, the rules as received, the
    Active policy page from a separate replay, the reconstructed coverage history (shown only in the Reports step),
    and the facts behind its plain-language distinctions. Each is checked here; a failure stops the build."""
    from ap_sim.app import catalog
    from ap_sim.domain import calculations as calc, policy
    from ap_sim.domain.records import Invoice, InvoiceLine, Receipt
    from ap_sim.engine.engine import _as_of
    from ap_sim.grading import g8
    from ap_sim.training.prompt import SYSTEM_PROMPT_V2

    norm = lambda x: " ".join(x.split())  # noqa: E731
    first = obs_all[0]
    recs = lambda o, role: [x for r in o["regions"] if r["role"] == role for x in r["records"]]  # noqa: E731
    head, line = recs(first, "invoice_header")[0], recs(first, "invoice_lines")[0]
    scen = factory()
    by_id = {r.id: r for r in scen.records}
    po_line = line["fields"]["po_line"]

    # 1. Transaction context: all from the first page the agent received.
    context = {"supplier": head["fields"]["supplier"], "po": head["fields"]["po"], "invoice": head["id"],
               "invoice_line": line["id"], "po_line": po_line, "quantity": _qty(line["fields"]["quantity"]),
               "unit": line["fields"]["quantity"]["unit"], "unit_price": line["fields"]["unit_price"],
               "amount": line["fields"]["amount"], "received_turn": 1}
    receipts_seen = [x for o in obs_all for x in recs(o, "receipts")]
    need(all(x["fields"]["po_line"] == po_line for x in receipts_seen) and coverage_po_line(st) == po_line,
         f"every receipt the agent saw, and the coverage response, are on the invoice's PO line {po_line}", checks)
    others = [x["id"] for x in coverage["other_active"] + coverage["cancelled"]]
    need(all(next(r for r in scen.records if isinstance(r, InvoiceLine) and r.invoice == i).po_line == po_line for i in others),
         f"engine: the other invoices {', '.join(others)} each have one line, on {po_line} (the Invoices on PO line page shows no line ID)", checks)
    need(po_line not in cap["sft"]["pages_by_turn"][2], "the Invoices on PO line page the agent saw at turn 2 shows no PO line ID", checks)
    need(not any(o["page"] == "purchase_order" for o in obs_all),
         "the agent never opened the Purchase order page, so the item name and ordered quantity were never received", checks)

    # 2. Every comparison result, at the stored check (turn 1) and after the recheck (turn 5).
    lab = catalog.ENUMS
    def comps(o, role):
        return [{"id": c["id"], "version": c["version"], "comparison": c["fields"]["comparison"],
                 "label": lab["comparison"][c["fields"]["comparison"]], "effect": lab["effect"][c["fields"]["effect"]],
                 "result": lab["result"][c["fields"]["result"]], "evaluated_at": c["fields"]["evaluated_at"]} for c in recs(o, role)]
    turn5 = next(o for o in obs_all if obs_turn[o["observation_id"]] == 5)
    comparisons = {"then": comps(first, "blocking_comparisons"), "now": comps(turn5, "changed:blocking_comparisons"),
                   "then_turn": 1, "now_turn": 5}
    need([c["id"] for c in comparisons["then"]] == [c["id"] for c in comparisons["now"]]
         and [c["result"] for c in comparisons["then"] if c["result"] != "Pass"] == ["Fail"]
         and all(c["result"] == "Pass" for c in comparisons["now"]),
         "the same five comparison records: one failed at the stored check, all five pass after the recheck", checks)

    # 3. The rules, as the agent received them in its instructions before turn 1.
    prompt = norm(SYSTEM_PROMPT_V2)
    workflow = [{"title": t, "text": x} for t, x in rules.WORKFLOW_RULES]
    report = [{"title": t, "text": x} for t, x in rules.REPORT_REQUIREMENTS]
    need(all(norm(f"{r['title']}. {r['text']}") in prompt for r in workflow + report)
         and msgs["sft"][0]["content"] == msgs["grpo"][0]["content"]
         and msgs["sft"][0]["content"] == SYSTEM_PROMPT_V2,
         "every workflow rule and report requirement shown is verbatim in the instructions both agents received", checks)

    # 4. The Active policy page: neither agent opened it. Shown from a separate replay (a real click on its link at
    # the start), which changes no business record.
    for run in ("sft", "grpo"):
        pages = [o["page"] for o in [cap[run]["log"]["initial_observation"]] + [s["result"]["observation"] for s in cap[run]["log"]["steps"] if s["result"].get("observation")]]
        need("policy" not in pages, f"{run}: the agent never opened the Active policy page", checks)
    link = next(c for r in first["regions"] for c in r["controls"] if c["name"] == "Active policy")
    call = copy.deepcopy(next(c for m in msgs["sft"] if m.get("tool_calls") for c in m["tool_calls"]))
    call["function"] = {"name": "click", "arguments": {"element_id": link["id"]}}
    hyp = capture("test-V5-12", factory, msgs["sft"], stop_after=0, extra_call=call)
    pp = hyp["extra_page"]
    need(pp["page"] == "policy" and pp["business_unchanged"] and "Active policy" in pp["html"],
         f"separate replay: clicking Active policy at the start opens that page ({pp['clock']}) and changes no business record", checks)
    eng = cap["sft"]["env"]._layer.session.engine
    inv_id = eng.current_invoice
    cover, joint = calc.available_coverage(eng.store, po_line, inv_id), calc.joint_invoice_quantity(eng.store, inv_id, po_line)
    per_profile = {p: dict((n, r) for n, _, r in policy.evaluate(eng.store, inv_id, p))["invoice_vs_receipt"] for p in policy.PROFILES}
    need(cover == joint and all(r == "pass" for r in per_profile.values()) and scen.policy == "sandbox-v1",
         "coverage equals the invoice quantity exactly, and the invoice-vs-receipt rule passes under every policy profile "
         "the system defines (equality passes; a tolerance only allows more)", checks)

    # 5. Coverage history, reconstructed with the engine's own as-of view. Shown only in the Reports step.
    def state(t, event):
        s_ = _as_of(scen.records, t)
        a = int(calc.available_coverage(s_, po_line, inv_id))
        return {"at": format_time(t), "event": event, "available": a, "short": max(0, context["quantity"] - a)}
    inv = by_id[inv_id]
    hist = [{**state(inv.evaluated_at, "The invoice's stored check"), "evaluated": True}]
    for r in sorted([r for r in scen.records if isinstance(r, (Receipt, Invoice)) and r.id != inv_id and r.posted_at > inv.evaluated_at],
                    key=lambda r: r.posted_at):
        hist.append(state(r.posted_at, f"{r.id} posted"))
    for r in scen.records:
        if isinstance(r, Invoice) and r.cancelled_at is not None:
            hist.append(state(r.cancelled_at, f"{r.id} cancelled"))
    hist.sort(key=lambda h: parse_time(h["at"]))
    need([(h["event"], h["available"], h["short"]) for h in hist] == [
        ("The invoice's stored check", 31, 32), ("GR-468064 posted", 80, 0), ("INV-296041 posted", 47, 16),
        ("INV-118633 posted", 30, 33), ("INV-296041 cancelled", 63, 0)],
        "reconstructed coverage after each recorded event: 31 at the check, then 80, 47, 30 and 63", checks)
    need(hist[3]["available"] == coverage["hypothetical_available"],
         "just before the cancellation, coverage was the 30 the hypothetical calculation gives", checks)
    for h in hist:
        h["reconstructed"] = True
        h.setdefault("evaluated", False)

    # 6. Facts behind the plain-language distinctions.
    need(all(set(r["fields"]) == {"movement", "po_line", "posted_at", "quantity", "reverses"} for r in receipts_seen),
         "a receipt record carries its posting time and no delivery date (posting is not the physical arrival)", checks)
    need(not any("pay" in a[0] or "pay" in a[2].lower() for a in catalog.ACTIONS)
         and not any("paid" in k or "pay" in v.lower() for k, v in catalog.ENUMS["invoice_state"].items()),
         "the system has no payment action and no paid state (release is not payment)", checks)
    d1 = parse_time("D1 09:00")
    need(parse_time("D-3 12:40") == d1 - 4 * 480 + 220, "D-3 12:40 is four business days before D1, at 12:40", checks)
    before = [r.posted_at for r in scen.records if isinstance(r, (Receipt, Invoice))] + \
             [r.cancelled_at for r in scen.records if isinstance(r, Invoice) and r.cancelled_at is not None] + [inv.evaluated_at]
    need(all(t < d1 for t in before) and all(parse_time(m["clock"]) >= d1 for m in cap["sft"]["moments"]),
         "every posting, the stored check and the cancellation are before D1 09:00; every response in the run is at or after it", checks)
    for run in ("sft", "grpo"):
        e = cap[run]["env"]._layer.session.engine
        c_ = e.store.get("INV-296041")
        need(c_.state == "cancelled" and c_.version == 2 and e.store.get(inv_id).state == "posted_released",
             f"{run}: at the end the system holds INV-492058 released and INV-296041 cancelled (Rev 2), whatever the report cites", checks)

    # 7. The grader's required evidence, regraded here.
    req = {}
    for run in ("sft", "grpo"):
        scenario, log, _ = cap[run]["env"]._episode()
        v = g8.grade(scenario, log)
        req[run] = [{k: r.get(k) for k in ("what", "record_id", "record_version", "field", "satisfied")} for r in v.diagnostics["required_evidence"]]
    need([(r["record_id"], r["field"]) for r in req["sft"] if not r["satisfied"]] == [("INV-296041", "state")]
         and all(r["satisfied"] for r in req["grpo"]),
         "regraded: SFT's report misses exactly one required item, INV-296041 state; GRPO's has every required item", checks)

    # 8. Records in the order the agent first received them (the Reports entrance list).
    order = []
    for o in obs_all:
        for r in o["regions"]:
            for x in r["records"]:
                if x["id"] not in [y["id"] for y in order]:
                    order.append({"id": x["id"], "type": x["type"], "turn": obs_turn[o["observation_id"]],
                                  "page": catalog.PAGE_TITLE[o["page"]]})

    return {"context": context, "comparisons": comparisons, "history": hist, "received_order": order,
            "rules": {"workflow": workflow, "report": report},
            "policy_page": {"html": pp["html"], "clock": pp["clock"], "label": "Separate replay, not part of the recorded investigation"},
            "required_evidence": req, "pre_cancel": hist[3], "post_cancel": hist[4]}


def coverage_po_line(st: list) -> str:
    return json.loads(st[3]["received_raw"])["coverage"]["po_line"]


CANCEL_QUOTE = "INV-296041 is cancelled and does not count"   # quoted on the report screen, from the step 2 note
DEMOS = "runs/phase4/sft-demos-v2-1"                             # the SFT-v2 training demonstrations
# Checks that read the stored demonstrations, which only the data archive holds. A build from the public release does
# not rerun them: it carries the author's results over from demo/verification/test-V5-12.public.json, labelled.
NOT_A_DEMONSTRATION = "test-V5-12 is not one of the 300 SFT demonstration cases"
NOT_IN_TRANSCRIPTS = "the invoice INV-492058 appears in none of the 300 SFT demonstration transcripts"
ARCHIVE_ONLY_CHECKS = (NOT_A_DEMONSTRATION, NOT_IN_TRANSCRIPTS)
RECORDED_SUFFIX = " (recorded in the author's build; not rerun: needs the data archive)"


def _notes(case: str, stored: dict, steps: dict, sources: dict, checks: list, recorded: dict | None = None) -> dict:
    """Where each recorded note shown on the page comes from: the `content` field of an assistant message in the stored
    evaluation record, the text the model generated before that message's tool call. Checked byte for byte against
    the steps the page shows, in both runs; and compared with the template that wrote the scripted SFT demonstrations
    (scripts/phase4/demos.py narrate) on the same conversation, which this case was never part of."""
    import pathlib
    import sys
    root = pathlib.Path(__file__).resolve().parents[1]
    if str(root / "scripts" / "phase4") not in sys.path:
        sys.path.append(str(root / "scripts" / "phase4"))
    import demos   # the SFT demonstration builder; only its narrate() is called, on the recorded conversation
    where = []
    for run, rec in stored.items():
        m = rec["messages"]
        idx = [k for k, x in enumerate(m) if x["role"] == "assistant"]
        need(len(idx) == len(steps[run]) - 1 == 6, f"{run}: six assistant messages, one per step", checks)
        for n, k in enumerate(idx):
            x, call = m[k], (m[k].get("tool_calls") or [{}])[0].get("function", {})
            need(isinstance(x.get("content"), str) and x["content"] and len(x["tool_calls"]) == 1,
                 f"{run}: message {k} is an assistant message with text and one tool call", checks)
            need(m[k - 1]["role"] in ("user", "tool"),
                 f"{run}: the note in message {k} follows the response shown at step {n + 1} (message {k - 1})", checks)
            need(steps[run][n]["note"] == x["content"],
                 f"{run}: the recorded note shown at step {n + 1} is message {k}'s content field, byte for byte", checks)
            need(demos.narrate(m[:k], call["name"], call["arguments"]) == x["content"],
                 f"{run}: the note in message {k} is word for word what the SFT demonstration template writes for that conversation", checks)
            if run == "sft":
                where.append({"step": n + 1, "message": k, "role": x["role"], "field": "content", "response_message": k - 1,
                              "call": call["name"]})
    need([s["note"] for s in steps["sft"][:-1]] == [s["note"] for s in steps["grpo"][:-1]],
         "the six recorded notes are identical in the two runs", checks)
    need(all(x["role"] == "assistant" for x in (stored["sft"]["messages"][w["message"]] for w in where))
         and [w["message"] for w in where] == [k for k, x in enumerate(stored["grpo"]["messages"]) if x["role"] == "assistant"],
         "the notes sit at the same message positions in both runs", checks)
    need(all(CANCEL_QUOTE in steps[r][1]["note"] for r in stored),
         f"both runs' step 2 note contains the sentence \"{CANCEL_QUOTE}\"", checks)
    if recorded is None:   # private inputs: read the stored demonstrations
        assert NOT_A_DEMONSTRATION.startswith(case)
        side = [json.loads(line)["case_id"] for line in (root / DEMOS / "sidecar.jsonl").read_text().splitlines()]
        need(len(side) == 300 and case not in side and all(c.startswith("sft-") for c in side), NOT_A_DEMONSTRATION, checks)
        texts = [t.read_text() for t in sorted((root / DEMOS / "transcripts").glob("*.md"))]
        need(len(texts) == 300 and all("INV-" in t for t in texts) and not any("INV-492058" in t for t in texts),
             NOT_IN_TRANSCRIPTS, checks)
    else:                  # public inputs: the author's results, labelled as not rerun
        for text in ARCHIVE_ONLY_CHECKS:
            if text not in recorded:
                raise Mismatch(f"no recorded result for: {text}")
            checks.append({"check": text + RECORDED_SUFFIX, "ok": bool(recorded[text]), "status": "recorded"})
            if not recorded[text]:
                raise Mismatch(text)
    from ap_sim.generator.splits import load_split, load_test
    test, sft = load_test(), load_split("sft")
    need(case in test and case not in sft and not set(test) & set(sft) and len(sft) == 300,
         f"{case} is one of the frozen test cases and not one of the 300 frozen sft cases, the split the SFT demonstrations "
         "were built from; the two frozen splits share no case", checks)
    meta = {f for f in stored["sft"] if f != "messages" and stored["sft"][f] != stored["grpo"].get(f)}
    need(meta <= {"citation_failure", "completion_tokens", "critical", "generation_seconds", "report_valid", "success",
                  "training_reward", "wall_seconds", "prompt_tokens"},
         f"outside the messages, the stored records differ only in grades, token counts and timings ({sorted(meta)})", checks)
    return {"where": where, "sources": sources, "record_fields_differing": sorted(meta), "cancel_quote": CANCEL_QUOTE,
            "template": "scripts/phase4/demos.py narrate", "demonstrations": DEMOS}


def _shared_report(stored: dict, checks: list) -> dict:
    """The report fields other than the evidence list: named exactly, and identical in the two finish calls."""
    def args(run):
        m = next(x for x in stored[run]["messages"] if x["role"] == "assistant" and x["tool_calls"][0]["function"]["name"] == "finish")
        return m["tool_calls"][0]["function"]["arguments"]
    fa, fb = args("sft"), args("grpo")
    need(set(fa) == set(fb) == {"final_disposition", "discrepancy_type", "findings"} and len(fa["findings"]) == len(fb["findings"]) == 1
         and set(fa["findings"][0]) == set(fb["findings"][0]) == {"discrepancy_type", "root_cause", "blocking_comparison", "evidence"},
         "each report has exactly: final_disposition, discrepancy_type and one finding (discrepancy_type, root_cause, blocking_comparison, evidence)", checks)
    def rest(f):
        f0 = f["findings"][0]
        return {"final_disposition": f["final_disposition"], "discrepancy_type": f["discrepancy_type"],
                "finding_discrepancy_type": f0["discrepancy_type"], "root_cause": f0["root_cause"],
                "blocking_comparison": f0["blocking_comparison"]}
    need(rest(fa) == rest(fb), "every report field except the evidence list is identical in the two reports", checks)
    return rest(fa)


def build(case: str, factory, stored: dict, steps: dict, counterfactual: dict, sources: dict | None = None,
          recorded: dict | None = None) -> tuple[dict, dict]:
    """The exhibit data and its verification report. `steps` are build_data.steps_for() per run; `counterfactual` is
    page_claims()'s engine-computed counterfactual ({"available", "billed"}, with the cancelled bill made active)."""
    checks: list = []
    msgs = {run: rec["messages"] for run, rec in stored.items()}

    # 1. The two recordings, message by message, and their replayed states.
    S, G = msgs["sft"], msgs["grpo"]
    need(len(S) == len(G), "both recordings have the same number of messages", checks)
    differing = [i for i, (a, b) in enumerate(zip(S, G)) if json.dumps(a, sort_keys=True) != json.dumps(b, sort_keys=True)]
    need(len(differing) == 1, f"exactly one stored message differs between the recordings (found {differing})", checks)
    i = differing[0]
    a, b = S[i], G[i]
    need(a["role"] == b["role"] == "assistant" and a.get("content") == b.get("content"),
         "the differing message is an assistant message with identical note text", checks)
    need(len(a["tool_calls"]) == len(b["tool_calls"]) == 1 and a["tool_calls"][0]["function"]["name"] == "finish"
         == b["tool_calls"][0]["function"]["name"], "the differing message is the finish call in both", checks)
    fa, fb = a["tool_calls"][0]["function"]["arguments"], b["tool_calls"][0]["function"]["arguments"]
    ea, eb = fa["findings"][0]["evidence"], fb["findings"][0]["evidence"]
    extra = [x for x in eb if x not in ea]
    need(len(eb) == len(ea) + 1 and len(extra) == 1 and [x for x in eb if x != extra[0]] == ea,
         "GRPO's evidence list is SFT's with exactly one item added", checks)
    stripped = copy.deepcopy(fb)
    stripped["findings"][0]["evidence"] = [x for x in eb if x != extra[0]]
    need(json.dumps(stripped, sort_keys=True) == json.dumps(fa, sort_keys=True),
         "apart from that item, the two finish calls' arguments are identical", checks)
    shared_ids = json.dumps(fa).count("INV-296041")
    need(shared_ids == 0, "SFT's report does not mention INV-296041 anywhere", checks)

    cap = {run: capture(case, factory, msgs[run]) for run in ("sft", "grpo")}
    for run in cap:
        need(cap[run]["results"] == [m["content"] for m in msgs[run][1:] if m["role"] in ("user", "tool")],
             f"{run}: the capturing replay reproduces every stored response byte for byte", checks)
    ms, mg = cap["sft"]["moments"], cap["grpo"]["moments"]
    need([(m["clock"], m["page"], m["state_version"], m["business_hash"], sha(m["html"])) for m in ms]
         == [(m["clock"], m["page"], m["state_version"], m["business_hash"], sha(m["html"])) for m in mg],
         "both replays pass through the same clocks, pages, state versions, business states and rendered pages", checks)
    need(cap["sft"]["log"]["final_hash"] == cap["grpo"]["log"]["final_hash"],
         "both replays end in the same business state", checks)
    for run, mm in msgs.items():
        oks = [json.loads(x["content"]).get("ok") for x in mm if x["role"] == "tool"]
        need(oks and all(o is True for o in oks), f"{run}: every tool result in the recording has ok: true (no rejected call)", checks)
    shared = {"messages": len(S), "identical_messages": len(S) - 1, "differing_message": i,
              "difference": "the finish call's arguments: GRPO's evidence list has one more item",
              "extra_item": extra[0], "shared_items": len(ea)}

    # 2. The interface: the browser surface reads the rendered pages and must reproduce every response.
    browser = {}
    for run in ("sft", "grpo"):
        got = capture(case, factory, msgs[run], surface_factory=BrowserSurface)
        same = got["results"] == cap[run]["results"]
        browser[run] = {"responses": len(got["results"]), "identical": same}
        need(same, f"{run}: replayed on the browser surface, every response is byte-identical to the recording", checks)

    moments = ms
    pages, page_index = [], []
    for m in moments:
        if m["html"] not in pages:
            pages.append(m["html"])
        page_index.append(pages.index(m["html"]))
    need(_without_clock_chip(moments[2]["html"]) == _without_clock_chip(moments[3]["html"])
         and moments[2]["html"] != moments[3]["html"],
         "the coverage call changed only the Business time chip on the page", checks)
    for m in moments:
        need("observation_id" not in m["html"] and "available_coverage" not in m["html"],
             f"turn {m['turn']}: the page carries no observation envelope or calculator fields", checks)
    obs_all = [cap["sft"]["log"]["initial_observation"]] + [s["result"]["observation"] for s in cap["sft"]["log"]["steps"]
                                                             if s["result"].get("observation")]
    need(not any("truncated" in o for o in obs_all), "no observation in the run was cut short", checks)
    need({c["enabled"] for o in obs_all for r in o["regions"] for c in r["controls"]} == {True},
         "every control in every observation is marked enabled (the interface has no disabled controls)", checks)

    # 3. Each turn's next control is on the page it was clicked from.
    turns = []
    st = steps["sft"]
    for n, m in enumerate(moments, start=1):
        step = st[n - 1]
        act = step["actions"][0] if step["actions"] else None
        cid = act["arguments"].get("element_id") if act and act["tool"] == "click" else None
        if cid:
            hits = re.findall(rf'data-agent-id="{cid}"[^>]*>([^<]*)<', m["html"])
            need(hits == [act["control"]["name"]],
                 f"turn {n}: the clicked control {cid} appears once on its page, named '{act['control']['name']}'", checks)
        received = step["received_raw"]
        need(received == cap["sft"]["results"][n - 1], f"turn {n}: the response shown is the stored response", checks)
        turns.append({"turn": n, "page_index": page_index[n - 1], "page": m["page"], "clock": m["clock"],
                      "observation_id": m["observation_id"], "control_id": cid,
                      "control_name": act["control"]["name"] if cid else None,
                      "tool": act["tool"] if act else None,
                      "system_invoice": m["system_invoice"], "received_invoice": m["received_invoice"],
                      "received_matches_system": {k: m["received_invoice"][k]["value"] == m["system_invoice"][k]
                                                  for k in ("version", "state", "eligibility", "evaluated_at")}})
    obs_turn = cap["sft"]["obs_turn"]

    # 4. The invoice card: the values shown are the system's; the latest received record is kept beside them.
    for t in turns:
        need(t["system_invoice"]["state"] in LABEL, f"turn {t['turn']}: the invoice state has a plain label", checks)
    v = {t["turn"]: t["system_invoice"] for t in turns}
    need((v[4]["version"], v[4]["eligibility"], v[4]["state"], v[4]["evaluated_at"]) == (1, "not_eligible", "posted_blocked", "D-3 12:40"),
         "turn 4: Rev 1, not eligible, on hold, checks evaluated D-3 12:40", checks)
    need((v[5]["version"], v[5]["eligibility"], v[5]["state"], v[5]["evaluated_at"]) == (2, "eligible", "posted_blocked", "D1 09:15"),
         "turn 5: Rev 2, eligible, still on hold, checks evaluated D1 09:15", checks)
    need((v[6]["version"], v[6]["eligibility"], v[6]["state"], v[6]["evaluated_at"]) == (3, "eligible", "posted_released", "D1 09:15"),
         "turn 6: Rev 3, eligible, released, evaluation time unchanged", checks)
    rf = {t["turn"]: t["received_invoice"] for t in turns}
    need(rf[4]["eligibility"]["turn"] == 1 and rf[4]["state"]["turn"] == 2 and rf[4]["state"]["page"] == "Invoices on PO line"
         and all(rf[n][f]["turn"] == n for n in (5, 6) for f in ("version", "state", "eligibility", "evaluated_at")),
         "the agent last saw eligibility at turn 1 and Rev and state at turn 2 before the recheck; each later turn's response carried all four", checks)
    need(all(all(t["received_matches_system"].values()) for t in turns if t["turn"] >= 4),
         "on turns 4 to 6 every invoice value the agent last received equals the system's", checks)
    inv_id = cap["sft"]["log"]["current_invoice"]
    makers = [x for x in cap["sft"]["log"]["attempts"] if x["accepted"] and inv_id in x["changed"]]
    versions = [{"version": 1, "made_by": None, "at": None}] + [
        {"version": i + 2, "made_by": next(a["control"]["name"] for s_ in st for a in s_["actions"]
                                           if a["tool"] == "click" and a["control"]["name"].split()[0].lower() == x["op"]),
         "at": format_time(x["at"])} for i, x in enumerate(makers)]
    need([t["system_invoice"]["version"] for t in turns] == [1, 1, 1, 1, 2, 3] and len(versions) == 3,
         "the invoice has three stored versions in the replay: Rev 1 at the start, Rev 2 and Rev 3 from the two accepted operations", checks)
    need([(x["made_by"], x["at"]) for x in versions[1:]] == [("Reprocess invoice", "D1 09:15"), ("Release invoice", "D1 09:20")],
         "Rev 2 was stored by Reprocess invoice at D1 09:15 and Rev 3 by Release invoice at D1 09:20", checks)
    # Each call is issued at the clock of the response before it; its response arrives one action (5 minutes) later.
    # An operation's change is stamped with the call time, so a version's time is the call time, not the response time.
    need(all(versions[k]["at"] == turns[n - 2]["clock"] for k, n in ((1, 5), (2, 6))),
         "Rev 2 and Rev 3 carry their call times (D1 09:15, D1 09:20): the clock of the response before each call", checks)
    for ver in versions:
        ver.update({k: next(t["system_invoice"][k] for t in turns if t["system_invoice"]["version"] == ver["version"])
                    for k in ("state", "eligibility", "evaluated_at")})
    reprocess_at = next(x for x in cap["sft"]["log"]["attempts"] if x["op"] == "reprocess")["at"]
    need(format_time(reprocess_at) == v[5]["evaluated_at"] and turns[4]["clock"] == "D1 09:20",
         "the reprocess ran at D1 09:15; its response arrived at D1 09:20", checks)

    # 5. Coverage, from the turn-4 response, with the cancelled bill's quantity from the page seen at turn 2.
    cov_raw = json.loads(st[3]["received_raw"])
    cov = cov_raw["coverage"]
    receipts = [{"id": r["id"], "version": r["version"], "quantity": _qty(r["quantity"]), "posted_at": r["posted_at"]}
                for r in cov["receipts"]]
    need(not cov["reversals"], "no receipt reversals on the order line", checks)
    others = [{"id": o["id"], "version": o["version"], "quantity": _qty(o["quantity"])} for o in cov["other_active_invoices"]]
    net, avail, inv_q = _qty(cov["net_posted_receipts"]), _qty(cov["available_coverage"]), _qty(cov["invoice_quantity"])
    need(net == sum(r["quantity"] for r in receipts) and avail == net - sum(o["quantity"] for o in others)
         and _qty(cov["invoice_quantity_minus_available_coverage"]) == inv_q - avail,
         "the coverage response's figures add up: received minus other active invoices is available coverage", checks)

    def seen_in(record_id: str) -> tuple[dict, str]:
        for o in obs_all:
            for r in o["regions"]:
                for rec in r["records"]:
                    if rec["id"] == record_id:
                        return rec, o["observation_id"]
        raise Mismatch(f"{record_id} is in no observation")

    from ap_sim.app import catalog as _cat
    obs_page = {o["observation_id"]: _cat.PAGE_TITLE[o["page"]] for o in obs_all}

    for x in receipts + others:
        rec, oid = seen_in(x["id"])
        need(rec["version"] == x["version"] and _qty(rec["fields"]["quantity"]) == x["quantity"],
             f"{x['id']}: the page the agent saw at turn {obs_turn[oid]} shows the same version and quantity", checks)
        x["seen"] = {"observation_id": oid, "turn": obs_turn[oid], "page": obs_page[oid]}
        x["posted_at"] = rec["fields"]["posted_at"]
    cancelled = []
    for c in cov["cancelled_invoices_not_counted"]:
        rec, oid = seen_in(c["id"])
        need(rec["version"] == c["version"] and rec["fields"]["state"] == "cancelled",
             f"{c['id']}: the turn-{obs_turn[oid]} page shows it cancelled, at the version the calculator lists", checks)
        cancelled.append({"id": c["id"], "version": c["version"], "quantity": _qty(rec["fields"]["quantity"]),
                          "posted_at": rec["fields"]["posted_at"], "cancelled_at": rec["fields"]["cancelled_at"],
                          "seen": {"observation_id": oid, "turn": obs_turn[oid], "page": obs_page[oid]},
                          "quantity_source": "the Invoices on PO line page"})
    need(len(cancelled) == 1 and avail - cancelled[0]["quantity"] == counterfactual["available"]
         and counterfactual["billed"] == inv_q,
         "the hypothetical coverage (cancelled invoice still active) matches the engine's own calculation", checks)
    inv_line = cov["invoice_line"]
    rec, oid = seen_in(inv_line["id"])
    need(_qty(rec["fields"]["quantity"]) == inv_q and rec["version"] == inv_line["version"],
         f"{inv_line['id']}: the invoice line the agent saw at turn {obs_turn[oid]} is for {inv_q} EA at the version the calculator lists", checks)
    checked_at = parse_time(v[4]["evaluated_at"])
    later = sorted({r["id"] for r in receipts + others + cancelled if parse_time(r["posted_at"]) > checked_at})
    need(later == ["GR-468064", "INV-118633", "INV-296041"],
         "three of the records on the chart were recorded after the invoice's stored check at D-3 12:40", checks)
    coverage = {"turn": 4, "scale_max": net, "receipts": receipts, "other_active": others, "net": net, "available": avail,
                "invoice": {"id": cov["invoice"], "line": inv_line["id"], "quantity": inv_q,
                            "seen": {"observation_id": oid, "turn": obs_turn[oid], "page": obs_page[oid]}},
                "cancelled": cancelled, "hypothetical_available": counterfactual["available"],
                "checked_at": v[4]["evaluated_at"], "recorded_after_check": later}
    need(coverage["scale_max"] >= max(inv_q, avail), "every quantity fits the 80-unit scale", checks)
    coverage["at_check"] = _why_held(factory, cap["sft"], obs_all, obs_turn, coverage, checks)

    # 6. A separate, hypothetical replay: the recorded calls 1 to 3, then Release invoice. Not part of either run.
    release = next(a for s in st for a in s["actions"] if a["tool"] == "click" and a["control"]["name"] == "Release invoice")
    call = copy.deepcopy(next(c for m in S if m.get("tool_calls") for c in m["tool_calls"]))
    call["function"] = {"name": "click", "arguments": {"element_id": release["arguments"]["element_id"]}}
    hyp = capture(case, factory, S, stop_after=3, extra_call=call)
    result = next(r for r in hyp["extra"]["observation"]["regions"] if r["role"] == "result")["records"][0]["fields"]
    need(result["outcome"] == "rejected" and "reprocess the invoice first" in result["message"],
         "hypothetical replay: clicking Release invoice before a reprocess is refused", checks)
    need(hyp["env"]._layer.session.engine.invoice.state == "posted_blocked",
         "hypothetical replay: the refusal leaves the invoice on hold", checks)
    rule4 = next(t for t, _ in rules.WORKFLOW_RULES if t.startswith("4."))
    need("Asking to release while" in dict(rules.WORKFLOW_RULES)[rule4] and "policy violation" in dict(rules.WORKFLOW_RULES)[rule4],
         "workflow rule 4 counts asking to release too early as a policy violation", checks)
    ops = [x["op"] for x in cap["sft"]["log"]["attempts"]]
    need(ops == ["reprocess", "release"] and all(x["accepted"] for x in cap["sft"]["log"]["attempts"]),
         "the recorded runs reprocess before they release, and the system accepted both", checks)
    from ap_sim.app import catalog
    need(not any(a[0] == "finish" or "report" in a[2].lower() for a in catalog.ACTIONS),
         "the interface has no control for filing a report (finish is a tool only)", checks)
    hypothetical = {"label": "Hypothetical replay, not part of either recording",
                    "calls": "the recorded calls 1 to 3, then click Release invoice", "outcome": result["outcome"],
                    "message": result["message"], "rule": rule4}

    cap["sft"]["pages_by_turn"] = {t["turn"]: pages[t["page_index"]] for t in turns}
    walk = _walkthrough(factory, msgs, cap, obs_all, obs_turn, coverage, st, checks)
    walk["notes"] = _notes(case, stored, steps, sources or {}, checks, recorded)
    walk["shared_report"] = _shared_report(stored, checks)
    data = {"walkthrough": walk, "pages": pages, "turns": turns, "coverage": coverage, "shared": shared, "versions": versions,
            "invoice_labels": {"state": LABEL, "system_state": SYSTEM_LABEL, "eligibility": ELIGIBILITY},
            "rule4": {"title": rule4, "text": dict(rules.WORKFLOW_RULES)[rule4]},
            "hypothetical_release": {"outcome": result["outcome"], "message": result["message"]},
            "virtual_width": VIRTUAL_WIDTH}
    report = {"checks": checks, "browser_surface": browser, "shared": {k: v for k, v in shared.items() if k != "extra_item"},
              "pages": [{"sha256": sha(p), "bytes": len(p.encode())} for p in pages], "hypothetical": hypothetical,
              "ok": all(c["ok"] for c in checks)}
    return data, report
