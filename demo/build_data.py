"""Build the demo page's data for test case test-V5-12 (SFT-v2 and GRPO run 1, primary evaluation).

Every value the page shows comes from this script, which uses the project's own engine and grader:

  1. Replay. Each stored episode is replayed call by call through the frozen environment (APReceiptEnvV2, loop-guard/1,
     purpose "evaluation"), the way the evaluation harness executed calls (rollout.trl_tool_message). The first page and
     every tool result must be byte-identical to the stored messages, and the system prompt must equal the frozen one.
  2. Grade. The replayed episode is graded by g8, and the record is rebuilt with evaluation.records.episode_record.
     Every grader field must equal the stored record. Fields that come from the model's tokens, not from the engine or
     the grader, are carried over from the record and listed as such.
  3. Edits. For "Edit a copy of the report", each subset of the evidence items found in either report is substituted
     into a copy of each run's finish call. The episode is replayed with that copy and graded by g8. The page shows only
     these verdicts.

Any mismatch stops the build with a non-zero exit, and no data file is written.

    .venv/bin/python demo/build_data.py [--released DIR]

--released DIR also checks that DIR's sft-v2_test-V5-12.json and grpo-seed-1_test-V5-12.json (the public release's
data/episodes files) parse to the same records as the stored ones.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import itertools
import json
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "scripts/gpu"), str(ROOT / "scripts/posthoc")]

import posthoc_common as c  # noqa: E402
import exhibit_data  # noqa: E402
from ap_sim.evaluation import records as records_mod  # noqa: E402
from ap_sim.evaluation import rollout  # noqa: E402
from ap_sim.grading import g8  # noqa: E402
from ap_sim.training.environment import APReceiptEnvV2  # noqa: E402
from ap_sim.training.loop_guard import LOOP_GUARD  # noqa: E402
from ap_sim.training.prompt import SYSTEM_PROMPT_V2, USER_PREFIX  # noqa: E402

CASE = "test-V5-12"
RUNS = [  # (key, label, stored cell, released file name)
    ("sft", "SFT model", c.R2 / "sft-v2" / "test-greedy" / "episodes.jsonl", "sft-v2_test-V5-12.json"),
    ("grpo", "GRPO model", c.R2 / "grpo" / "test-greedy" / "episodes.jsonl", "grpo-seed-1_test-V5-12.json"),
]
# Each step: the page its received data comes from, a short label, the question the record answers, and the label of
# the agent's next move with the call it must be (tool, control name). All checked against both runs.
STEPS = [
    ("invoice", "The blocked invoice", "What is being billed, and why is payment on hold?",
     "Next: Check other bills", ("click", "Invoices on PO line")),
    ("po_line_invoices", "Other bills", "How many units have already been billed on other invoices?",
     "Next: Check deliveries", ("click", "Receipt history")),
    ("receipts", "Deliveries", "How many units have been delivered and recorded?",
     "Next: Run the coverage calculator", ("coverage", None)),
    ("coverage", "Coverage", "Do the recorded deliveries cover this bill?",
     "Next: See what the recheck returns", ("click", "Reprocess invoice")),
    ("receipts", "Recheck", "Does the invoice pass when it is checked again?",
     "Next: Release the invoice", ("click", "Release invoice")),
    ("receipts", "Release", "Is the payment hold lifted?",
     "Next: The reviewer's view", ("finish", None)),
    ("finish", "Reports", None, None, None),
]
OUT = ROOT / "demo" / "site" / "data" / "test-V5-12.js"
VERIFICATION = ROOT / "demo" / "verification" / "test-V5-12.json"

# Record fields that come from the model's tokens or the run, not from the engine or grader: carried over, not recomputed.
TOKEN_FIELDS = {"stop_reason", "finish_result_dropped", "malformed_tool_calls", "finish_reason", "last_token",
                "turn_parse", "think_turns"}
RUN_FIELDS = {"sample", "tool_turns", "prompt_tokens", "completion_tokens", "wall_seconds", "generation_seconds",
              "messages"}


# Critical flags that make an action premature or prohibited (the page's "No prohibited or premature action")
PREMATURE = {"pending_before_final_check", "pending_when_resolvable", "release_while_blocking_comparison_fails",
             "release_without_current_eligibility"}


class Mismatch(SystemExit):
    pass


def stored_record(path: pathlib.Path) -> tuple[dict, str]:
    for line in path.read_text().splitlines():
        rec = json.loads(line)
        if rec["case"] == CASE:
            return rec, line
    raise Mismatch(f"{CASE} not in {path}")


def replay(messages: list[dict], factory, *, check: bool) -> tuple[APReceiptEnvV2, list[dict]]:
    """Replay the assistant calls of `messages`. With check, every result must be byte-identical to the stored one."""
    env = APReceiptEnvV2({CASE: factory}, execution_rule=LOOP_GUARD)
    first = env.reset(scenario=CASE, purpose="evaluation")
    tools = rollout.trl_tool_dict(env)
    checks = []
    if check:
        checks.append({"what": "system prompt", "identical": messages[0]["content"] == SYSTEM_PROMPT_V2})
        checks.append({"what": "first page (message 1)", "identical": messages[1]["content"] == USER_PREFIX + first})
    k = 2
    while k < len(messages):
        m = messages[k]
        if m["role"] == "assistant" and m.get("tool_calls"):
            got = [rollout.trl_tool_message(tools, call) for call in m["tool_calls"]]
            if check:
                want = messages[k + 1:k + 1 + len(got)]
                for j, (g, w) in enumerate(zip(got, want)):
                    checks.append({"what": f"tool result (message {k + 1 + j}, {g['name']})",
                                   "identical": g["content"] == w["content"] and g["name"] == w["name"],
                                   "bytes": len(w["content"].encode())})
                if len(got) != len(want):
                    checks.append({"what": f"tool results after message {k}", "identical": False})
            k += 1 + len(got)
        else:
            k += 1
    return env, checks


def verdict(env, classification: dict) -> dict:
    """The grader's verdict on the replayed episode, with the two requirements the page takes from the evaluation's
    own episode record (records.episode_record, the code that wrote the stored records): report_valid, and the
    attempted violations and critical flags behind "No prohibited or premature action"."""
    rec = records_mod.episode_record(env, classification)
    scenario, log, _ = env._episode()
    v = g8.grade(scenario, log)
    d = v.diagnostics
    return {
        "full_success": v.reward == 1,
        "right_final_action": bool(d["business_outcome_correct"]),
        "expected": v.expected, "reached": v.reached,
        "critical": sorted(v.critical),
        "finish_accepted": bool(d["finish_accepted"]),
        "citation_problems": list(d.get("citation_problems") or []),
        "required_evidence": [{k: r.get(k) for k in ("what", "record_id", "record_version", "field", "satisfied")}
                              for r in d.get("required_evidence") or []],
        "discrepancy_type": d.get("discrepancy_type"),
        "grader_version": d.get("grader_version"),
        "valid_evidence_report": rec["report_valid"],
        "no_prohibited_or_premature": rec["violations"]["attempted"] == 0 and not (set(rec["critical"]) & PREMATURE),
    }


def finish_call(messages: list[dict]) -> tuple[int, dict]:
    for i, m in enumerate(messages):
        for call in (m.get("tool_calls") or []) if m["role"] == "assistant" else []:
            if call["function"]["name"] == "finish":
                return i, call["function"]["arguments"]
    raise Mismatch("no finish call")


def key(item: dict) -> str:
    return json.dumps(item, sort_keys=True)


def with_evidence(messages: list[dict], items: list[dict]) -> list[dict]:
    """A copy of the transcript whose finish call carries `items` as its finding's evidence (nothing else changed)."""
    out = copy.deepcopy(messages)
    i, _ = finish_call(out)
    for call in out[i]["tool_calls"]:
        if call["function"]["name"] == "finish":
            call["function"]["arguments"]["findings"][0]["evidence"] = copy.deepcopy(items)
    return out


# Page content ----------------------------------------------------------------------------------------------------
def controls_by_id(obs: dict | None) -> dict:
    out = {}
    for region in (obs or {}).get("regions") or []:
        for ctl in region.get("controls") or []:
            out[ctl["id"]] = ctl
    return out


def describe_call(call: dict, last_obs: dict | None) -> dict:
    fn = call["function"]
    name, args = fn["name"], fn["arguments"]
    ctl = controls_by_id(last_obs).get(args.get("element_id")) if name == "click" else None
    return {"tool": name, "arguments": args, "control": ctl}


def steps_for(messages: list[dict]) -> list[dict]:
    """One step per note: what the agent had received when it wrote the note, the note, and the action that followed."""
    steps = []
    received_raw = messages[1]["content"]
    received = json.loads(received_raw[len(USER_PREFIX):])
    last_obs = received
    k = 2
    while k < len(messages):
        m = messages[k]
        if m["role"] != "assistant":
            k += 1
            continue
        calls = m.get("tool_calls") or []
        steps.append({"received": received, "received_raw": received_raw, "note": m.get("content") or "",
                      "actions": [describe_call(call, last_obs) for call in calls]})
        results = messages[k + 1:k + 1 + len(calls)]
        k += 1 + len(calls)
        if results:
            received_raw = results[-1]["content"]
            received = json.loads(received_raw)
            if isinstance(received, dict) and received.get("observation"):
                last_obs = received["observation"]
    steps.append({"received": received, "received_raw": received_raw, "note": None, "actions": []})  # finish result
    return steps


def records_seen(steps: list[dict]) -> list[dict]:
    """Every record in a page the agent received, with the step at which it was received."""
    out = []
    for i, st in enumerate(steps):
        r = st["received"]
        if "coverage" in r:  # the calculator's result is a tool result, not a page; listed so a note can be checked
            out.append({"step": i, "observation_id": None, "page": "coverage", "clock": r.get("clock"),
                        "region": "coverage", "record": {"id": "Coverage result", "type": "coverage_result",
                                                         "version": None, "fields": r["coverage"]}})
            continue
        obs = r.get("observation") if "observation" in r else r
        for region in (obs or {}).get("regions") or []:
            for rec in region.get("records") or []:
                out.append({"step": i, "observation_id": obs.get("observation_id"), "page": obs.get("page"),
                            "clock": obs.get("clock"), "region": region.get("role"), "record": rec})
    return out


def mentions(messages: list[dict]) -> list[dict]:
    """Where the cancelled invoice appears: in what the agent received, in its notes, and in its calls."""
    out = []
    for i, m in enumerate(messages):
        if m["role"] == "system":
            continue
        text = m["content"] if isinstance(m["content"], str) else json.dumps(m["content"])
        where = {"user": "received (first page)", "tool": "received (tool result)", "assistant": "note"}[m["role"]]
        for hit in re.finditer(r"INV-296041|(?i:cancel\w*)", text):
            out.append({"message": i, "where": where, "match": hit.group(0), "at": hit.start()})
        if m["role"] == "assistant":
            args = json.dumps([cl["function"] for cl in m.get("tool_calls") or []])
            n = len(re.findall(r"INV-296041", args))
            if n:
                out.append({"message": i, "where": "call arguments", "match": "INV-296041", "count": n})
    return out


def story(steps: list[dict]) -> tuple[dict, list[dict]]:
    """Figures for the page's plain-English explanations, read from what the agents received, and every claim those
    explanations make, each checked here. A claim that does not hold stops the build."""
    from ap_sim.events.clock import parse_time

    def obs(i):
        r = steps[i]["received"]
        return r.get("observation") if "observation" in r else r

    def recs(o, role):
        return [x for reg in o["regions"] if reg["role"] == role for x in reg["records"]]

    q = lambda v: int(v["value"])  # noqa: E731  quantities in this case are whole units
    inv = recs(obs(0), "invoice_header")[0]
    line = recs(obs(0), "invoice_lines")[0]
    checks0 = recs(obs(0), "blocking_comparisons")
    bills = recs(obs(1), "po_line_invoices")
    receipts = recs(obs(2), "receipts")
    cov = steps[3]["received"]["coverage"]
    checks1 = recs(obs(4), "changed:blocking_comparisons")
    head1 = recs(obs(4), "changed:invoice_header")[0]
    head2 = recs(obs(5), "changed:invoice_header")[0]
    evaluated = inv["fields"]["evaluated_at"]
    other_active = [b for b in bills if b["id"] != inv["id"] and b["fields"]["state"] != "cancelled"]
    cancelled = [b for b in bills if b["fields"]["state"] == "cancelled"]
    received_total = sum(q(r["fields"]["quantity"]) for r in receipts)
    billed = q(line["fields"]["quantity"])
    left = received_total - sum(q(b["fields"]["quantity"]) for b in other_active)
    failed = [c for c in checks0 if c["fields"]["effect"] == "blocking" and c["fields"]["result"] == "fail"]
    t = parse_time
    claims = [
        ("payment is on hold", inv["fields"]["state"] == "posted_blocked" and inv["fields"]["eligibility"] == "not_eligible"),
        ("exactly one blocking check failed, billed vs received", [c["fields"]["comparison"] for c in failed] == ["invoice_vs_receipt"]),
        ("every other blocking check passed", all(c["fields"]["result"] == "pass" for c in checks0 if c["fields"]["effect"] == "blocking" and c not in failed)),
        ("the checks ran when the invoice was evaluated", all(c["fields"]["evaluated_at"] == evaluated for c in checks0)),
        ("one other active bill and one cancelled bill", len(other_active) == 1 and len(cancelled) == 1),
        ("no reversals among the receipts", all(r["fields"]["movement"] == "receipt" for r in receipts)),
        ("only the first delivery was recorded before the check",
         [r["id"] for r in receipts if t(r["fields"]["posted_at"]) < t(evaluated)] == [receipts[0]["id"]]),
        ("the second delivery was recorded after the check", t(receipts[1]["fields"]["posted_at"]) > t(evaluated)),
        ("the cancellation came after the check", t(cancelled[0]["fields"]["cancelled_at"]) > t(evaluated)),
        ("deliveries minus the other active bill leave exactly the quantity billed", left == billed),
        ("the calculator agrees", q(cov["available_coverage"]) == left and q(cov["net_posted_receipts"]) == received_total
         and q(cov["other_active_quantity"]) == sum(q(b["fields"]["quantity"]) for b in other_active)
         and [x["id"] for x in cov["cancelled_invoices_not_counted"]] == [cancelled[0]["id"]] and not cov["reversals"]),
        ("after the recheck every blocking check passes and the invoice is eligible",
         all(c["fields"]["result"] == "pass" for c in checks1) and head1["fields"]["eligibility"] == "eligible"),
        ("after the release the invoice is released", head2["fields"]["state"] == "posted_released"),
    ]
    out = [{"claim": c, "holds": bool(ok)} for c, ok in claims]
    bad = [c for c, ok in claims if not ok]
    if bad:
        raise Mismatch(f"story claims do not hold: {bad}")
    facts = {
        "invoice": {"id": inv["id"], "line_id": line["id"], "billed": billed, "unit_price": line["fields"]["unit_price"],
                    "amount": line["fields"]["amount"], "evaluated_at": evaluated, "state": inv["fields"]["state"],
                    "eligibility": inv["fields"]["eligibility"]},
        "checks_before": [{"id": c["id"], **c["fields"]} for c in checks0],
        "checks_after": [{"id": c["id"], **c["fields"]} for c in checks1],
        "eligibility_after": head1["fields"]["eligibility"], "state_after_release": head2["fields"]["state"],
        "other_active": [{"id": b["id"], "units": q(b["fields"]["quantity"]), "posted_at": b["fields"]["posted_at"]} for b in other_active],
        "cancelled": [{"id": b["id"], "units": q(b["fields"]["quantity"]), "posted_at": b["fields"]["posted_at"],
                       "cancelled_at": b["fields"]["cancelled_at"]} for b in cancelled],
        "receipts": [{"id": r["id"], "units": q(r["fields"]["quantity"]), "posted_at": r["fields"]["posted_at"]} for r in receipts],
        "received_total": received_total, "left": left,
        "calculator_available": q(cov["available_coverage"]),
    }
    return facts, out


EVAL_COMMIT = "01dd084"   # the primary evaluation's commit (paper, Supplement S1.1)
TOOL_CODE = ["src/ap_sim/training/environment.py", "src/ap_sim/interfaces/tools.py", "src/ap_sim/training/prompt.py"]
# Historical fingerprints of TOOL_CODE as it was at EVAL_COMMIT, written from the private history (--write-fingerprints).
# The public build compares against them; they are supplied by the author and do not authenticate the commit.
FINGERPRINTS = ROOT / "demo" / "verification" / "tool_code_01dd084.json"
KEEP_DOCSTRINGS = {"src/ap_sim/training/environment.py"}   # = build_release.KEEP_DOCSTRINGS: these docstrings are tool schemas


def _verify_release():
    """The release's verifier, for its syntax_hash: scripts/verify_release.py in the release, release/minimal/ here."""
    import importlib.util
    path = next(p for p in (ROOT / "scripts" / "verify_release.py", ROOT / "release" / "minimal" / "verify_release.py") if p.exists())
    spec = importlib.util.spec_from_file_location("verify_release", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fingerprints_from_history() -> dict:
    """TOOL_CODE at EVAL_COMMIT, read with git show (private repository only): sha256 of the exact bytes, and the
    release's structural hash (verify_release.syntax_hash), which the edited publication copies must also give."""
    vr = _verify_release()
    commit = subprocess.run(["git", "rev-parse", EVAL_COMMIT], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    files = []
    for path in TOOL_CODE:
        raw = subprocess.run(["git", "show", f"{commit}:{path}"], cwd=ROOT, capture_output=True, check=True).stdout
        files.append({"path": path, "bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest(),
                      "syntax_sha256": vr.syntax_hash(raw.decode(), path in KEEP_DOCSTRINGS),
                      "public_docstrings_in_syntax_hash": path in KEEP_DOCSTRINGS})
    return {"about": ("Historical fingerprints of the agent's tool code at the primary evaluation's commit, supplied by the author from "
                      "the private repository. sha256 is the sha256 of the file's exact bytes at that commit. syntax_sha256 is the "
                      "release's structural hash (scripts/verify_release.py syntax_hash: the syntax tree without docstrings, keeping "
                      "public functions' docstrings where public_docstrings_in_syntax_hash is true, because they become tool schemas). "
                      "The release's copies of these files had comments and docstrings edited for publication, so their bytes differ; "
                      "their syntax_sha256 must still match. These values let a reader check the released code against the author's "
                      "record. They do not independently authenticate the private commit."),
            "commit": EVAL_COMMIT, "files": files}


def tool_code_claims(claim, mode: str, recorded: dict | None) -> None:
    """Whether the tool code the build uses is the evaluation's. Private: git diff against EVAL_COMMIT, and the exact
    bytes against the fingerprints, which must equal a fresh read of the history. Public: each file's bytes or its
    structural hash against the fingerprints, and PUBLIC_EDITS.json's original_sha256 against them; the git diff is
    carried over from the author's build, labelled as not rerun."""
    fp = json.loads(FINGERPRINTS.read_text())
    if mode == "private":
        unchanged = subprocess.run(["git", "diff", "--quiet", EVAL_COMMIT, "--", *TOOL_CODE], cwd=ROOT).returncode == 0
        claim(f"tool code unchanged since {EVAL_COMMIT}", unchanged)
        claim(f"the published fingerprints equal a fresh read of {EVAL_COMMIT}", fp == fingerprints_from_history())
        claim(f"tool code: the exact bytes equal the {EVAL_COMMIT} fingerprints",
              all(hashlib.sha256((ROOT / f["path"]).read_bytes()).hexdigest() == f["sha256"] for f in fp["files"]))
        return
    vr = _verify_release()
    edits = {}
    if (ROOT / "PUBLIC_EDITS.json").exists():
        edits = {r["path"]: r for r in json.loads((ROOT / "PUBLIC_EDITS.json").read_text())["files"]}
    rows = []
    for f in fp["files"]:
        raw = (ROOT / f["path"]).read_bytes()
        same_bytes = hashlib.sha256(raw).hexdigest() == f["sha256"]
        same_code = vr.syntax_hash(raw.decode(), f["public_docstrings_in_syntax_hash"]) == f["syntax_sha256"]
        chain = f["path"] not in edits or edits[f["path"]]["original_sha256"] == f["sha256"]
        rows.append(same_bytes or (same_code and chain))
    claim(f"tool code matches the author's {EVAL_COMMIT} fingerprints (exact bytes, or the same syntax tree with the publication "
          "copy's original sha256 equal to the fingerprint); rerun", rows and all(rows))
    for text in PRIVATE_HISTORY_CLAIMS:
        if text not in recorded:
            raise Mismatch(f"no recorded result for: {text}")
        claim(f"{text} (recorded in the author's build; not rerun: needs the private repository)", recorded[text], status="recorded")

# The plain task summary: each clause with the recorded instruction text it comes from (all must be in the prompt).
TASK_CLAUSES = [
    ("One supplier invoice is blocked.", ["One supplier invoice is blocked."]),
    ("The agent must find out why, gather any evidence it needs, and resolve the case using only the actions its role allows.",
     ["Investigate why, obtain any evidence you need, and resolve the case with the authorized actions available to your role."]),
    ("It can open pages and run a calculator that subtracts other active bills from the recorded deliveries.",
     ["click(element_id) opens a page or performs a case action.", "A coverage(invoice_id) tool computes the invoice's available coverage from the current records", "Available coverage = net posted receipts on the PO line (receipts minus reversals) minus the quantity of every other active invoice on the same PO line."]),
    ("It can request a delivery confirmation from the warehouse and request a receipt posting.",
     ["Request a delivery confirmation from the warehouse", 'click "Request receipt posting"']),
    ("It can wait, and it can reprocess the invoice to check it again.",
     ["advance_time(minutes) lets business time pass", "Reprocess the invoice to re-evaluate it on the current records"]),
    ("It cannot post a goods receipt itself.", ["AP cannot post goods receipts."]),
    ("It ends by filing a report with its decision (release, keep blocked or pending) and the records it relied on.",
     ["call finish with your final disposition (release, keep_blocked or pending)", "the evidence you relied on"]),
    ("It has at most 40 tool calls and until D5 17:00 of simulated business time.",
     ["You have at most 40 tool calls in total", "The business horizon is D5 17:00."]),
]

# "Words used here": one plain sentence each, with what it is checked against (prompt text, a recorded field, or the paper).
GLOSSARY = [
    ("Invoice, bill", "A supplier's request for payment. On this page the two words mean the same thing.",
     ("record", "invoice", "INV-492058", "state", "posted_blocked")),
    ("Purchase order (PO)", "The company's order to the supplier. This invoice bills against PO-298721.",
     ("record", "invoice", "INV-492058", "po", "PO-298721")),
    ("Order line", "The item on the purchase order. Here it is PO-298721-1, and every bill and delivery shown belongs to it.",
     ("record", "invoice", "INV-492058-1", "po_line", "PO-298721-1")),
    ("EA", "Each, meaning individual units.", ("record", "invoice", "INV-492058-1", "quantity", {"unit": "EA", "value": "63"})),
    ("Delivery, receipt", "A record that goods arrived on the order line. The Receipt history page lists them.",
     ("record", "receipts", "GR-710411", "movement", "receipt")),
    ("Coverage", "Units delivered on the order line minus units on other active bills for it. Cancelled bills do not count.",
     ("prompt", "Available coverage = net posted receipts on the PO line (receipts minus reversals) minus the quantity of every other active invoice on the same PO line. Cancelled invoices do not count.")),
    ("Coverage calculator", "A read-only tool that computes coverage from the current records. A report cannot cite it, so it must cite the records themselves.",
     ("prompt", "It is not a page: cite records from the pages where you saw them.")),
    ("Blocking check", "A comparison the invoice must pass before it can be released.",
     ("prompt", "Asking to release while a blocking comparison fails, or before eligibility is established on the current records, is a policy violation")),
    ("Blocked, on hold", "A blocking check failed, so the invoice may not be released until a reprocess finds it eligible.",
     ("prompt", "Release only when the latest reprocess found the invoice eligible")),
    ("Stale block", "A block from a check that ran before later changes to the records, so it may no longer be right.",
     ("prompt", "Blocks can be stale. The comparison results on the invoice were evaluated at the time shown. Receipts posted, invoices cancelled, or a policy that took effect after that time are not reflected.")),
    ("Reprocess, recheck", "A case action that re-evaluates the invoice's checks on the current records.",
     ("prompt", "Reprocess the invoice to re-evaluate it on the current records")),
    ("Eligible", "The latest reprocess found that the invoice may be released.",
     ("record", "receipts", "ACT-777733", "message", "Invoice reprocessed; eligibility: Eligible.")),
    ("Release", "The case action that lifts the hold. Afterwards the invoice's state is posted_released.",
     ("record", "receipts", "INV-492058", "state", "posted_released")),
    ("Cancelled bill", "A bill whose state is cancelled. It does not count against the deliveries.",
     ("prompt", "Cancelled invoices do not count.")),
    ("Version", "Every record carries a version number, which goes up by one each time the record changes.",
     ("prompt", "Pages contain regions with records (each with an id and a version)")),
    ("D1, D0, D-3", "Business days. D1 is the first day of the investigation, D0 the business day before it, and so on. A business day runs from 09:00 to 17:00.",
     ("prompt", "Business time runs only from 09:00 to 17:00")),
    ("Tool call", "One action the agent takes through a tool, such as click or coverage. At most 40 are allowed.",
     ("prompt", "You have at most 40 tool calls in total")),
    ("Note", "The text the agent wrote in the same message as each tool call. It is shown verbatim.", ("notes",)),
    ("Report", "The structured report the agent files with the finish tool at the end. Filing it performs no business action.",
     ("prompt", "finish performs no business action")),
    ("Evidence citation", "A report entry naming a record, its version and the field value the agent saw on a page.",
     ("prompt", "Observed entries cite what you actually saw")),
    ("Grader", "The grader works out the correct action from the case's facts and the system's rules. It also checks whether the filed report cites the required evidence.",
     ("paper", "section 3.3")),
    ("Full success", "The right final action, no prohibited or premature action, and a valid evidence report, all three together.",
     ("paper", "section 3.3")),
    ("SFT", "Trained on worked examples.", ("paper", "section 4.1")),
    ("GRPO", "The same model after reinforcement learning.", ("paper", "section 4.1")),
]

CANCELLED_SENTENCE = "Other active invoices on the PO line: INV-118633 for 17 EA; INV-296041 is cancelled and does not count."


def page_claims(data: dict, stored: dict, factory) -> tuple[dict, list[dict]]:
    """Every factual claim the page's own wording makes, checked here against the recordings, the recorded prompt,
    the replayed engine or the evaluated code. Any claim that fails stops the build."""
    import subprocess
    from ap_sim.domain import calculations as calc
    from transformers.utils import get_json_schema
    norm = lambda s: " ".join(s.split())  # noqa: E731
    prompt = norm(SYSTEM_PROMPT_V2)
    results: list[dict] = []

    def claim(name, ok, detail=None, status=None):
        results.append({"claim": name, "holds": bool(ok), **({"detail": detail} if detail is not None else {}),
                        **({"status": status} if status else {})})

    sft, grpo = data["runs"]["sft"], data["runs"]["grpo"]

    # Task summary clauses
    for plain, quotes in TASK_CLAUSES:
        claim(f"task summary: {plain}", all(norm(q) in prompt for q in quotes))

    # Glossary
    def page_field(page, rid, field):
        for st in sft["steps"]:
            r = st["received"]
            o = r.get("observation") if "observation" in r else r
            if not o or o.get("page") != page:
                continue
            for reg in o["regions"]:
                for x in reg["records"]:
                    if x["id"] == rid and field in x["fields"]:
                        yield x["fields"][field]
    gloss = []
    for term, text, check in GLOSSARY:
        if check[0] == "prompt":
            ok = norm(check[1]) in prompt
        elif check[0] == "record":
            ok = check[4] in list(page_field(*check[1:4]))
        elif check[0] == "notes":
            ok = all(m.get("content") and m.get("tool_calls") for r in stored.values() for m in r["messages"] if m["role"] == "assistant")
        else:
            ok = True   # paper definitions: listed as such on the page
        claim(f"glossary: {term}", ok)
        gloss.append({"term": term, "text": text, "source": check[0] if check[0] != "paper" else f"paper, {check[1]}"})

    # Turn count: every tool call of each run is a turn on the page
    calls = {r: sum(len(m.get("tool_calls") or []) for m in stored[r]["messages"] if m["role"] == "assistant") for r in stored}
    claim("turn count: every recorded tool call is a turn, in both runs",
          all(calls[r] == data["runs"][r]["record"]["efficiency"]["calls"] == len(data["runs"][r]["steps"]) - 1 for r in stored)
          and len(set(calls.values())) == 1)
    claim("turn count: the last tool call is finish", all(data["runs"][r]["steps"][-2]["actions"][0]["tool"] == "finish" for r in stored))
    claim("turn count: the limit is 40 tool calls", norm("You have at most 40 tool calls in total") in prompt)

    # Both runs match: note text and tool call, turn by turn
    match = [{"note": a["note"] == b["note"], "call": a["actions"] == b["actions"]} for a, b in zip(sft["steps"][:-1], grpo["steps"][:-1])]
    claim("the runs made the same moves until the final report",
          all(m["call"] for m in match[:-1]) and not match[-1]["call"] and match[-1]["note"])
    lines = [x for reg in (sft["steps"][0]["received"])["regions"] for x in reg["records"] if x["type"] == "invoice_line"]
    claim("the invoice bills one item (one line, on one order line)", len(lines) == 1)

    # Element id provenance: each clicked id is a control in the latest observation the agent had received
    prov = []
    for i, st in enumerate(sft["steps"][:-1]):
        a = st["actions"][0]
        if a["tool"] != "click":
            prov.append(None)
            continue
        latest = None
        for s in sft["steps"][:i + 1]:
            r = s["received"]
            o = r.get("observation") if "observation" in r else (r if "regions" in r else None)
            if o:
                latest = o
        ctl = next((c for reg in latest["regions"] for c in reg["controls"] if c["id"] == a["arguments"]["element_id"]), None)
        claim(f"element id at turn {i + 1} is '{a['control']['name']}' on the latest page", ctl is not None and ctl["name"] == a["control"]["name"])
        prov.append({"element_id": ctl["id"], "name": ctl["name"], "role": ctl["role"], "page": latest["page"],
                     "observation_id": latest["observation_id"], "state_version": latest["state_version"], "clock": latest["clock"]})

    # Replay to just before the reprocess: the coverage call did not change the page, and the invoice still holds its old check
    env = APReceiptEnvV2({CASE: factory}, execution_rule=LOOP_GUARD)
    env.reset(scenario=CASE, purpose="evaluation")
    tools = rollout.trl_tool_dict(env)
    msgs = stored["sft"]["messages"]
    assistants = [m for m in msgs if m["role"] == "assistant"]
    for m in assistants[:2]:
        for cl in m["tool_calls"]:
            rollout.trl_tool_message(tools, cl)
    session = env._layer.session
    page_before = session.page
    for cl in assistants[2]["tool_calls"]:   # the coverage call
        rollout.trl_tool_message(tools, cl)
    eng = session.engine
    inv = eng.store.get(eng.current_invoice)
    claim("the coverage call did not change the current page", session.page == page_before == "receipts")
    claim("the coverage result carries no page", json.loads(msgs[7]["content"]).get("observation") is None)
    claim("just before the reprocess the invoice is still version 1, not eligible, evaluated at D-3 12:40",
          inv.version == 1 and inv.eligibility == "not_eligible" and inv.state == "posted_blocked"
          and from_clock(inv.evaluated_at) == data["story"]["invoice"]["evaluated_at"])
    # Counterfactual: the cancelled bill active again, through the engine's own coverage function
    import copy as _copy
    s2 = _copy.deepcopy(eng.store)
    old = s2.get("INV-296041")
    s2.replace(old.model_copy(update={"state": "posted_released", "version": old.version + 1}))
    cf = int(calc.available_coverage(s2, eng.po_line, eng.current_invoice))
    claim("counterfactual: with the cancelled bill active, coverage would be 30 units, short of 63",
          cf == 30 == 80 - 17 - 33 and int(calc.joint_invoice_quantity(s2, eng.current_invoice, eng.po_line)) == 63)

    # Eligibility versus status: the version diff of the invoice across the recheck and the release
    def header(step_i, role):
        r = sft["steps"][step_i]["received"]
        o = r.get("observation") if "observation" in r else r
        return next(x for reg in o["regions"] if reg["role"] == role for x in reg["records"])
    v1, v2, v3 = header(0, "invoice_header"), header(4, "changed:invoice_header"), header(5, "changed:invoice_header")
    claim("recheck: eligibility changed from not_eligible to eligible and a new version was stored",
          v1["fields"]["eligibility"] == "not_eligible" and v2["fields"]["eligibility"] == "eligible" and v2["version"] == v1["version"] + 1)
    claim("recheck: payment status unchanged (still posted_blocked)", v1["fields"]["state"] == v2["fields"]["state"] == "posted_blocked")
    claim("release: status changed to posted_released in the next version", v3["fields"]["state"] == "posted_released" and v3["version"] == v2["version"] + 1)
    diff = {"before": v1, "after": v2, "released": v3}

    # Reasoning versus report
    turn2 = [data["runs"][r]["steps"][1]["note"] for r in ("sft", "grpo")]
    claim("both agents wrote the cancelled-invoice sentence, identically, at turn 2", all(CANCELLED_SENTENCE in t for t in turn2) and turn2[0] == turn2[1])
    cites = {r: [e for e in (data["runs"][r]["report"]["findings"][0]["evidence"] + (data["runs"][r]["report"].get("evidence") or []))
                 if e.get("record_id") == "INV-296041"] for r in ("sft", "grpo")}
    claim("SFT's report has no evidence item for INV-296041", cites["sft"] == [])
    claim("GRPO's report cites INV-296041, state = cancelled", len(cites["grpo"]) == 1 and cites["grpo"][0]["field"] == "state" and cites["grpo"][0]["value"] == "cancelled")

    # Filed: each run's finish was accepted
    for r in ("sft", "grpo"):
        last = json.loads(stored[r]["messages"][-1]["content"])
        claim(f"{r}: finish was accepted", last.get("ok") is True and data["runs"][r]["verdict"]["finish_accepted"])

    # The three requirements and the overall result, from the rebuilt records (equal to the stored ones)
    reqs = {}
    premature = PREMATURE
    for r in ("sft", "grpo"):
        rec = data["runs"][r]["record"]
        reqs[r] = {"right_final_action": rec["outcome_correct"],
                   "no_prohibited_or_premature": rec["violations"]["attempted"] == 0 and not (set(rec["critical"]) & premature),
                   "valid_evidence_report": rec["report_valid"], "full_success": rec["success"]}
    claim("requirements: SFT yes, yes, no, no; GRPO yes, yes, yes, yes",
          list(reqs["sft"].values()) == [True, True, False, False] and list(reqs["grpo"].values()) == [True, True, True, True])
    claim("the edited-copy table's requirement fields equal the rebuilt records for both reports as filed",
          all(data["runs"][r]["verdict"][f] == reqs[r][f] for r in ("sft", "grpo") for f in ("valid_evidence_report", "no_prohibited_or_premature"))
          and all(data["runs"][r]["verdict"]["right_final_action"] == reqs[r]["right_final_action"]
                  and data["runs"][r]["verdict"]["full_success"] == reqs[r]["full_success"] for r in ("sft", "grpo")))

    # Tools: definitions as the chat template builds them, from code unchanged since the evaluation commit; select always rejected
    tool_code_claims(claim, MODE, RECORDED and RECORDED["page_claims"])
    env2 = APReceiptEnvV2({CASE: factory}, execution_rule=LOOP_GUARD)
    first = json.loads(env2.reset(scenario=CASE, purpose="evaluation"))
    rejected = []
    for reg in first["regions"]:
        for c in reg["controls"]:
            res = json.loads(env2.select(c["id"], "x"))
            rejected.append(res.get("ok") is False)
    claim("select is rejected on every control of the first page", rejected and all(rejected))
    tool_defs = [get_json_schema(t) for t in rollout.trl_tools(env2)]

    bad = [x["claim"] for x in results if not x["holds"]]
    if bad:
        raise Mismatch(f"page claims do not hold: {bad}")
    return ({"task_clauses": [{"plain": p, "quotes": q} for p, q in TASK_CLAUSES], "glossary": gloss,
             "calls": calls["sft"], "call_limit": 40, "match": match, "provenance": prov, "diff": diff,
             "counterfactual": {"available": cf, "billed": 63}, "cancelled_sentence": CANCELLED_SENTENCE,
             "grpo_citation": cites["grpo"][0], "requirements": reqs, "tools": tool_defs, "eval_commit": EVAL_COMMIT,
             "system_prompt": SYSTEM_PROMPT_V2}, results)


def from_clock(t: int) -> str:
    from ap_sim.events.clock import format_time
    return format_time(t)


def revision() -> dict:
    """The source revision the build ran from: the commit and whether the working tree had uncommitted changes."""
    import subprocess
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "uncommitted_changes": bool(run("status", "--porcelain", "--", "demo", "src"))}


def public_file_bytes(rec: dict) -> bytes:
    """The bytes of a record's public data/episodes/ file, as release/minimal/build_release.py writes it."""
    return (json.dumps(rec, indent=1, ensure_ascii=False) + "\n").encode()


def sanitized(report: dict) -> dict:
    """The verification report for publication: the substantive evidence and its hashes, without the private
    repository's branch, commit or uncommitted-change state, and with every check marked by whether a build from the
    public release reruns it (archive_only / private_history: carried over from this build, labelled as not rerun)."""
    out = {k: v for k, v in report.items() if k not in ("revision", "data_file_sha256")}
    out["private_build_data_file_sha256"] = report.get("data_file_sha256")
    out["about"] = ("The verification report of the author's build of the walkthrough's data from the full stored records "
                    "(private mode), without development metadata. Checks listed under not_rerun_in_public_build need "
                    "artifacts the public release does not contain; a public build carries their results over from this file "
                    "and labels them as not rerun.")
    out["not_rerun_in_public_build"] = {
        "archive_only": [c["check"] for c in report["exhibit"]["checks"] if c["check"] in exhibit_data.ARCHIVE_ONLY_CHECKS],
        "private_repository": [x["claim"] for x in report["page_claims"] if x["claim"] in PRIVATE_HISTORY_CLAIMS],
        "archive_only_report_fields": ["runs.*.stored_record_sha256 (sha256 of the record's line in the full episodes.jsonl)",
                                       "runs.*.released_file_matches (only with --released)"]}
    return out


PRIVATE_HISTORY_CLAIMS = (f"tool code unchanged since {EVAL_COMMIT}", f"the published fingerprints equal a fresh read of {EVAL_COMMIT}",
                          f"tool code: the exact bytes equal the {EVAL_COMMIT} fingerprints")
PUBLIC_VERIFICATION = ROOT / "demo" / "verification" / "test-V5-12.public.json"
REBUILD_REPORT = ROOT / "demo" / "verification" / "test-V5-12.rebuild.json"
MODE, RECORDED = "private", None


def main() -> None:
    global MODE, RECORDED
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", choices=("private", "public"), default="private",
                    help="private: the full stored records under runs/ (needs the data archive); public: the two "
                         "data/episodes/ files of the public release")
    ap.add_argument("--episodes", type=pathlib.Path, default=ROOT / "data" / "episodes", help="public: the episode files' folder")
    ap.add_argument("--out", type=pathlib.Path, default=OUT, help="the data file to write")
    ap.add_argument("--report", type=pathlib.Path, help="the verification report to write")
    ap.add_argument("--released", type=pathlib.Path, help="private: also check the public episode files in this folder")
    ap.add_argument("--write-fingerprints", action="store_true", help=f"private: write {FINGERPRINTS.name} from {EVAL_COMMIT}, then build")
    a = ap.parse_args()
    MODE = a.inputs
    report_path = a.report or (VERIFICATION if MODE == "private" else REBUILD_REPORT)
    if MODE == "public":
        if a.released or a.write_fingerprints:
            raise SystemExit("--released and --write-fingerprints need the private inputs")
        RECORDED = json.loads(PUBLIC_VERIFICATION.read_text())
        RECORDED = {"exhibit": {c["check"]: c["ok"] for c in RECORDED["exhibit"]["checks"]},
                    "page_claims": {x["claim"]: x["holds"] for x in RECORDED["page_claims"]},
                    "public_file_sha256": {r: v["public_file_sha256"] for r, v in RECORDED["runs"].items()}}
    elif a.write_fingerprints:
        FINGERPRINTS.write_text(json.dumps(fingerprints_from_history(), indent=1) + "\n")
    factory = c.cases("test")[CASE]
    report = {"case": CASE, "inputs": MODE, "runs": {}, "edits": {}, "ok": True}
    data = {"case": CASE, "runs": {}, "edit": {}}
    stored, sources = {}, {}

    for run, label, cell, released in RUNS:
        if MODE == "private":
            rec, line = stored_record(cell)
            sources[run] = {"path": str(cell.relative_to(ROOT)), "line": cell.read_text().splitlines().index(line) + 1}
            inputs = {"stored_record_sha256": hashlib.sha256(line.encode()).hexdigest(),
                      "public_file_sha256": hashlib.sha256(public_file_bytes(rec)).hexdigest()}
        else:
            raw = (a.episodes / released).read_bytes()
            rec = json.loads(raw)
            if rec.get("case") != CASE:
                raise Mismatch(f"{released}: not the record of {CASE}")
            sources[run] = {"path": f"data/episodes/{released}"}
            inputs = {"public_file_sha256": hashlib.sha256(raw).hexdigest(),
                      "public_file_is_the_verified_file": hashlib.sha256(raw).hexdigest() == RECORDED["public_file_sha256"][run]}
            if not inputs["public_file_is_the_verified_file"]:
                raise Mismatch(f"{released}: its sha256 differs from the file the author's build verified")
        stored[run] = rec
        msgs = rec["messages"]
        env, checks = replay(msgs, factory, check=True)
        got = records_mod.episode_record(env, {f: rec[f] for f in ("stop_reason", "finish_result_dropped",
                                                                    "malformed_tool_calls")})
        compared = sorted(set(got) - TOKEN_FIELDS - RUN_FIELDS)
        diffs = [f for f in compared if json.dumps(got[f], sort_keys=True) != json.dumps(rec.get(f), sort_keys=True)]
        missing = sorted(set(rec) - set(got) - TOKEN_FIELDS - RUN_FIELDS)
        v = verdict(env, {f: rec[f] for f in ("stop_reason", "finish_result_dropped", "malformed_tool_calls")})
        r = {**inputs, "byte_checks": checks,
             "all_bytes_identical": all(x["identical"] for x in checks),
             "record_fields_compared": compared, "record_fields_differing": diffs,
             "record_fields_not_rebuilt": missing, "carried_over_from_tokens": sorted(TOKEN_FIELDS & set(rec)),
             "stored": {"success": rec["success"], "critical": rec["critical"], "final_action": rec["final_action"],
                        "expected": rec["expected"]},
             "replayed": {"success": v["full_success"], "critical": v["critical"], "final_action": v["reached"],
                          "expected": v["expected"]}}
        if a.released:
            r["released_file_matches"] = json.loads((a.released / released).read_text()) == rec
        r["ok"] = (r["all_bytes_identical"] and not diffs and not missing
                   and r["stored"] == {**r["replayed"], "critical": rec["critical"]}
                   and sorted(rec["critical"]) == v["critical"] and r.get("released_file_matches", True))
        report["runs"][run] = r
        report["ok"] &= r["ok"]
        steps = steps_for(msgs)
        pages = [(st["received"].get("page") or ("coverage" if "coverage" in st["received"] else
                  (st["received"].get("observation") or {}).get("page") or "finish")) for st in steps]
        if pages != [s[0] for s in STEPS]:
            raise Mismatch(f"{run}: the steps' pages {pages} do not match the step labels")
        for st, (_, lbl, question, next_label, move) in zip(steps, STEPS):
            got_move = ((st["actions"][0]["tool"], (st["actions"][0]["control"] or {}).get("name"))
                        if st["actions"] else None)
            if len(st["actions"]) > 1 or (move and got_move != move) or (not move and got_move):
                raise Mismatch(f"{run}: step '{lbl}' has the move {got_move}, not {move}")
            st.update({"label": lbl, "question": question, "next_label": next_label})
        data["runs"][run] = {"label": label, "steps": steps, "verdict": v, "report": finish_call(msgs)[1],
                             "records_seen": records_seen(steps),
                             "record": {k: got[k] for k in ("success", "outcome_correct", "report_valid", "critical",
                                                            "violations", "efficiency", "expected", "final_action")}}
        report["runs"][run]["cancelled_invoice_mentions"] = mentions(msgs)

    # Edit a copy of the report: every subset of the evidence items in either report, in each run's copy.
    union, seen = [], set()
    for run, *_ in RUNS:
        for item in finish_call(stored[run]["messages"])[1]["findings"][0]["evidence"]:
            if key(item) not in seen:
                seen.add(key(item))
                union.append(item)
    data["edit"] = {"items": union, "verdicts": {}, "original_masks": {}}
    for run, *_ in RUNS:
        own = {key(x) for x in finish_call(stored[run]["messages"])[1]["findings"][0]["evidence"]}
        own_order = [key(x) for x in finish_call(stored[run]["messages"])[1]["findings"][0]["evidence"]]
        mask0 = "".join("1" if key(x) in own else "0" for x in union)
        data["edit"]["original_masks"][run] = mask0
        if [key(x) for x in union if key(x) in own] != own_order:
            raise Mismatch(f"{run}: its evidence order is not the union's order")
        table = {}
        for bits in itertools.product("01", repeat=len(union)):
            mask = "".join(bits)
            items = [x for x, b in zip(union, mask) if b == "1"]
            env, _ = replay(with_evidence(stored[run]["messages"], items), factory, check=False)
            table[mask] = verdict(env, {f: stored[run][f] for f in ("stop_reason", "finish_result_dropped", "malformed_tool_calls")})
        data["edit"]["verdicts"][run] = table
        same = table[mask0] == data["runs"][run]["verdict"]
        report["edits"][run] = {"states": len(table), "unedited_state_matches_recorded_verdict": same}
        report["ok"] &= same

    # The plain-English story: its figures and the claims its sentences make, from what both agents received.
    if [s["received_raw"] for s in data["runs"]["sft"]["steps"][:-1]] != \
            [s["received_raw"] for s in data["runs"]["grpo"]["steps"][:-1]]:
        raise Mismatch("the two runs received different data before the report")
    data["story"], report["story_claims"] = story(data["runs"]["sft"]["steps"])
    data["editor_lines_determine_verdict"] = all(
        v["full_success"] == (v["finish_accepted"] and all(r["satisfied"] for r in v["required_evidence"]))
        for t in data["edit"]["verdicts"].values() for v in t.values())
    if not data["editor_lines_determine_verdict"]:
        raise Mismatch("the editor's two lines do not determine the verdict in every state")
    data["claims"], report["page_claims"] = page_claims(data, stored, factory)
    try:
        data["exhibit"], report["exhibit"] = exhibit_data.build(
            CASE, factory, stored, {r: steps_for(stored[r]["messages"]) for r in stored}, data["claims"]["counterfactual"],
            sources=sources, recorded=RECORDED and RECORDED["exhibit"])
    except exhibit_data.Mismatch as exc:
        report["ok"], report["exhibit"] = False, {"ok": False, "failed": str(exc)}

    if MODE == "private":
        report["revision"] = revision()
    if "checks" in report.get("exhibit", {}):
        data["exhibit"]["verification"] = {"checks": report["exhibit"]["checks"], "hypothetical": report["exhibit"]["hypothetical"],
                                           "browser_surface": report["exhibit"]["browser_surface"]}
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if not report["ok"]:
        raise Mismatch(f"verification failed; see {report_path}. No data file written.")
    data["verification"] = {r: {"tool_results_checked": sum(1 for x in report["runs"][r]["byte_checks"]
                                                            if x["what"].startswith("tool result")),
                                "all_bytes_identical": report["runs"][r]["all_bytes_identical"],
                                "record_fields_compared": len(report["runs"][r]["record_fields_compared"])}
                            for r in report["runs"]}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("window.DEMO_DATA = " + json.dumps(data, sort_keys=True, ensure_ascii=False) + ";\n")
    report["data_file_sha256"] = hashlib.sha256(a.out.read_bytes()).hexdigest()
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    if MODE == "private":
        PUBLIC_VERIFICATION.write_text(json.dumps(sanitized(report), indent=2, sort_keys=True) + "\n")
    print(f"ok ({MODE} inputs): wrote {a.out} ({a.out.stat().st_size} bytes) and {report_path}"
          + (f", and {PUBLIC_VERIFICATION.relative_to(ROOT)}" if MODE == "private" else ""))


if __name__ == "__main__":
    main()
