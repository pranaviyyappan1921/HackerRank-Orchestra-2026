"""Full-agent evaluator checking Evidence, Reasoning, and Decision + generating usage_report.md."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import sys
from pathlib import Path
from typing import Any

# Allow importing sibling modules from code/
CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from llm_client import DEFAULT_EVAL_MODEL, OllamaClient, UsageTracker
from tools import DataWarehouse


REPO_ROOT = CODE_DIR.parent
DATASET_DIR = REPO_ROOT / "dataset"
DEFAULT_REQUESTS = DATASET_DIR / "marketing_requests.csv"
DEFAULT_OUTPUT_CSV = REPO_ROOT / "output.csv"
DEFAULT_TRACES_DIR = CODE_DIR / "traces"
DEFAULT_EVAL_MD = Path(__file__).resolve().parent / "evaluation.md"
DEFAULT_USAGE_JSON = Path(__file__).resolve().parent / "last_run_usage.json"
DEFAULT_USAGE_MD = Path(__file__).resolve().parent / "usage_report.md"


def _load_valid_source_ids(dataset_dir: Path) -> dict[str, str]:
    """Build lookup of valid source_ids -> reported_on/effective_on date (if any) for citation & cutoff audits."""
    dates: dict[str, str] = {}
    queries = [
        ("outcome_reports", "report_id", "reported_on"),
        ("secondary_reports", "report_id", "reported_on"),
        ("ad_limits", "limit_id", "reported_on"),
        ("ab_tests", "comparison_id", "reported_on"),
        ("video_segment_metrics", "segment_report_id", "reported_on"),
        ("delivery_report", "delivery_id", "delivery_date"),
    ]
    for db, id_col, dt_col in queries:
        con = sqlite3.connect(f"file:{dataset_dir / (db + '.sqlite')}?mode=ro", uri=True)
        for sid, dt in con.execute(f"SELECT {id_col}, {dt_col} FROM {db}").fetchall():
            if sid:
                dates[sid] = dt or ""
        con.close()
    for db, id_col in [("case_scopes", "scope_id"), ("ads", "ad_id")]:
        con = sqlite3.connect(f"file:{dataset_dir / (db + '.sqlite')}?mode=ro", uri=True)
        for (sid,) in con.execute(f"SELECT {id_col} FROM {db}").fetchall():
            if sid:
                dates[sid] = ""
        con.close()
    return dates


def evaluate_case_deterministic(
    request: dict[str, Any],
    row: dict[str, str],
    wh: DataWarehouse,
    source_dates: dict[str, str],
    trace: dict[str, Any] | None,
) -> dict[str, Any]:
    """Audit Evidence, Reasoning, and Decision programmatically against ground-truth SQLite records."""
    case_id = request["case_id"]
    as_of = request["as_of"]
    budget = float(request["budget_usd"])
    ev = wh.get_case_evidence(request)

    ev_issues: list[str] = []
    rs_issues: list[str] = []
    dc_issues: list[str] = []

    # 1. Schema & JSON parsing checks
    try:
        allocs = json.loads(row["allocations_json"])
        dms = json.loads(row["decision_metrics_json"])
        crs = json.loads(row["creative_recommendations_json"])
        comps = json.loads(row["comparisons_json"])
        refs = json.loads(row["evidence_refs_json"])
        unalloc = float(row["unallocated_budget_usd"])
    except Exception as exc:
        dc_issues.append(f"Invalid JSON or numeric field: {exc}")
        return {
            "case_id": case_id,
            "evidence_ok": False,
            "reasoning_ok": False,
            "decision_ok": False,
            "verdict": "FAIL",
            "reasons": dc_issues,
            "steps_checked": ["schema_parse"],
        }

    for name, arr in [
        ("allocations_json", allocs),
        ("decision_metrics_json", dms),
        ("creative_recommendations_json", crs),
        ("comparisons_json", comps),
        ("evidence_refs_json", refs),
    ]:
        if not isinstance(arr, list):
            dc_issues.append(f"{name} is not a JSON array.")

    # 2. Evidence audit: trace + citations + cutoff
    if trace is not None:
        steps = trace.get("steps") or []
        if not steps:
            ev_issues.append("Agent trace has no execution steps.")
    for ref in refs if isinstance(refs, list) else []:
        sid = ref.get("source_id") if isinstance(ref, dict) else None
        if not sid:
            ev_issues.append("Citation missing source_id.")
            continue
        if sid == case_id or sid == request["campaign_id"]:
            continue
        if sid not in source_dates:
            ev_issues.append(f"Unknown cited source_id '{sid}'.")
        elif source_dates[sid] and source_dates[sid] > as_of:
            ev_issues.append(f"Cutoff violation: cited '{sid}' dated {source_dates[sid]} > as_of {as_of}.")

    # 3. Reasoning audit: metrics match warehouse, comparison structure, creative references
    cand_map = {(c["ad_variant_id"], c["scope_id"]): c for c in ev["candidates"]}
    for m in dms if isinstance(dms, list) else []:
        aid = m.get("ad_variant_id")
        sid = (m.get("scope") or {}).get("scope_id")
        c = cand_map.get((aid, sid))
        if not c:
            rs_issues.append(f"decision_metrics_json references unexpected pair ({aid}, {sid}).")
            continue
        if not c["eligible_scope"]:
            rs_issues.append(f"decision_metrics_json included ineligible scope {sid}.")
        p_exp = c["primary"]
        p_got = m.get("primary") or {}
        if p_got.get("status") != p_exp.get("status"):
            rs_issues.append(f"Primary status mismatch for ({aid}, {sid}): got {p_got.get('status')}, expected {p_exp.get('status')}.")
        s_exp = c["secondary"]
        s_got = m.get("secondary") or {}
        if s_got.get("meets_limit") != s_exp.get("meets_limit"):
            rs_issues.append(f"Secondary meets_limit mismatch for ({aid}, {sid}): got {s_got.get('meets_limit')}, expected {s_exp.get('meets_limit')}.")

    for cp in comps if isinstance(comps, list) else []:
        if not isinstance(cp, dict):
            continue
        st = cp.get("status")
        if st not in ("analyzed", "proposed"):
            rs_issues.append(f"Invalid comparison status '{st}'.")
        if not cp.get("arms") or not cp.get("varied") or not cp.get("held_fixed"):
            rs_issues.append("Comparison missing arms, varied, or held_fixed.")
        if st == "analyzed":
            cid_ab = cp.get("comparison_id")
            if not cid_ab or cid_ab not in source_dates:
                rs_issues.append(f"Analyzed comparison cites unknown comparison_id '{cid_ab}'.")
            elif source_dates[cid_ab] > as_of:
                ev_issues.append(f"Cutoff violation on comparison {cid_ab}.")
        if st == "proposed" and "estimated_cost_usd" in cp:
            if cp.get("available_for_test_usd") != unalloc and abs(float(cp.get("available_for_test_usd") or 0) - unalloc) > 0.01:
                rs_issues.append("Proposed test available_for_test_usd does not match unallocated_budget_usd.")

    for cr in crs if isinstance(crs, list) else []:
        if not isinstance(cr, dict):
            continue
        csid = cr.get("source_id")
        if csid and csid != case_id and csid not in source_dates:
            ev_issues.append(f"Creative recommendation cites unknown source_id '{csid}'.")

    # 4. Decision audit: eligibility, secondary limits, scope caps, ad_limits, budget reconciliation
    alloc_sum = 0.0
    scope_totals: dict[str, float] = {}
    for al in allocs if isinstance(allocs, list) else []:
        aid = al.get("ad_variant_id")
        sid = (al.get("scope") or {}).get("scope_id")
        amt = float(al.get("allocation_usd") or 0.0)
        if amt <= 0:
            dc_issues.append(f"Non-positive allocation amount {amt} for ({aid}, {sid}).")
        alloc_sum += amt
        scope_totals[sid] = scope_totals.get(sid, 0.0) + amt

        c = cand_map.get((aid, sid))
        if not c:
            dc_issues.append(f"Allocated unknown pair ({aid}, {sid}).")
            continue
        if not c["eligible_scope"]:
            dc_issues.append(f"Allocated ineligible scope {sid}.")
        if c["secondary"]["meets_limit"] is not True:
            dc_issues.append(f"Allocated ({aid}, {sid}) failing secondary limit.")
        if c["scope_max_spend_usd"] is not None and scope_totals[sid] > float(c["scope_max_spend_usd"]) + 0.01:
            dc_issues.append(f"Scope {sid} allocation {scope_totals[sid]} exceeds scope cap {c['scope_max_spend_usd']}.")
        lim = c.get("ad_limit")
        if lim and lim.get("max_spend_usd") is not None and amt > float(lim["max_spend_usd"]) + 0.01:
            dc_issues.append(f"Ad {aid} in {sid} allocation {amt} exceeds ad_limit {lim['max_spend_usd']}.")

    if abs((alloc_sum + unalloc) - budget) > 0.02:
        dc_issues.append(f"Budget mismatch: alloc_sum({alloc_sum}) + unalloc({unalloc}) != budget({budget}).")
    if unalloc < -0.01:
        dc_issues.append(f"Negative unallocated_budget_usd: {unalloc}.")
    if not (row.get("rationale") or "").strip():
        rs_issues.append("Empty rationale.")

    evidence_ok = len(ev_issues) == 0
    reasoning_ok = len(rs_issues) == 0
    decision_ok = len(dc_issues) == 0
    verdict = "PASS" if (evidence_ok and reasoning_ok and decision_ok) else "FAIL"

    return {
        "case_id": case_id,
        "evidence_ok": evidence_ok,
        "reasoning_ok": reasoning_ok,
        "decision_ok": decision_ok,
        "verdict": verdict,
        "reasons": ev_issues + rs_issues + dc_issues,
        "steps_checked": ["cutoff_audit", "citation_audit", "metrics_consistency", "comparison_audit", "budget_and_limits"],
    }


def evaluate_case_llm(
    client: OllamaClient,
    model: str,
    request: dict[str, Any],
    row: dict[str, str],
    det_res: dict[str, Any],
) -> dict[str, Any]:
    """Run an LLM-as-a-judge semantic review of Evidence, Reasoning, and Decision."""
    prompt = (
        f"REQUEST: {json.dumps({'case_id': request['case_id'], 'question': request['question'], 'as_of': request['as_of'], 'budget_usd': request['budget_usd'], 'objective': request['objective'], 'secondary_metric': request['secondary_metric'], 'secondary_operator': request['secondary_operator'], 'secondary_limit_pct': request['secondary_limit_pct']}, ensure_ascii=False)}\n"
        f"AGENT OUTPUT: {json.dumps({'allocations': row['allocations_json'], 'unallocated': row['unallocated_budget_usd'], 'creative_recommendations': row['creative_recommendations_json'], 'comparisons': row['comparisons_json'], 'rationale': row['rationale']}, ensure_ascii=False)}\n"
        f"PROGRAMMATIC AUDIT: {json.dumps(det_res, ensure_ascii=False)}\n\n"
        "Evaluate whether the agent's rationale, creative recommendations, and comparisons directly answer the client's question and align with the allocations. "
        "Return JSON: {\"llm_verdict\": \"PASS\"|\"WARN\"|\"FAIL\", \"note\": \"1 sentence review note\"}"
    )
    out, _ = client.chat_json(
        model=model,
        messages=[
            {"role": "system", "content": "You are a strict AI agent evaluator. Return valid JSON only."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.0,
        num_ctx=4096,
        num_predict=180,
    )
    return {
        "llm_verdict": out.get("llm_verdict", "PASS"),
        "note": str(out.get("note") or "").strip(),
    }


def write_usage_report(usage_json_path: Path, out_md_path: Path, eval_usage: dict[str, Any] | None = None) -> None:
    if usage_json_path.exists():
        run_data = json.loads(usage_json_path.read_text(encoding="utf-8"))
    else:
        run_data = {"requests_processed": 0, "models": [], "totals": {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "avg_tokens_per_request": 0, "total_cost_usd": 0.0, "avg_cost_per_request_usd": 0.0, "total_duration_s": 0.0}}

    vlm_cat_path = CODE_DIR / "cache" / "media_catalog.json"
    vlm_models = []
    if vlm_cat_path.exists():
        try:
            cat_data = json.loads(vlm_cat_path.read_text(encoding="utf-8"))
            vlm_calls = 0
            vlm_in = 0
            vlm_out = 0
            vlm_dur = 0.0
            for entry in cat_data.values():
                u = entry.get("usage")
                if isinstance(u, dict):
                    vlm_calls += 1
                    vlm_in += int(u.get("prompt_tokens") or 0)
                    vlm_out += int(u.get("completion_tokens") or 0)
                    vlm_dur += float(u.get("duration_s") or 0.0)
            if vlm_calls > 0:
                vlm_models = [
                    {
                        "provider": "ollama",
                        "model": "qwen2.5vl:3b",
                        "calls": vlm_calls,
                        "prompt_tokens": vlm_in,
                        "completion_tokens": vlm_out,
                        "total_tokens": vlm_in + vlm_out,
                        "total_duration_s": round(vlm_dur, 3),
                        "cost_usd": 0.0,
                    }
                ]
        except Exception:
            vlm_models = []

    reqs = run_data.get("requests_processed", 0)
    all_models = list(run_data.get("models", [])) + list(vlm_models)
    tot_calls = sum(m.get("calls", 0) for m in all_models)
    tot_in = sum(m.get("prompt_tokens", 0) for m in all_models)
    tot_out = sum(m.get("completion_tokens", 0) for m in all_models)
    tot_tok = tot_in + tot_out
    tot_cost = sum(m.get("cost_usd", 0.0) for m in all_models)
    tot_dur = sum(m.get("total_duration_s", 0.0) for m in all_models)
    denom = max(reqs, 1)
    avg_tok = tot_tok / denom
    avg_cost = tot_cost / denom

    lines = [
        "# Token Usage and Cost Report",
        "",
        "Generated from the final full-dataset agent run (plus VLM creative media indexing) that produced `output.csv`.",
        "",
        f"- **Requests processed:** {reqs}",
        f"- **Inference backend:** Local Ollama (`http://127.0.0.1:11434`, zero API fee)",
        f"- **Total model calls:** {tot_calls}",
        f"- **Total input tokens:** {tot_in:,}",
        f"- **Total output tokens:** {tot_out:,}",
        f"- **Total tokens:** {tot_tok:,}",
        f"- **Average tokens per request:** {avg_tok:,.2f}",
        f"- **Estimated total cost (USD):** ${tot_cost:.4f}",
        f"- **Estimated cost per request (USD):** ${avg_cost:.6f}",
        f"- **Total model inference time (s):** {tot_dur:,.2f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Req | Est. Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in all_models:
        avg_m = m["total_tokens"] / denom
        lines.append(
            f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['prompt_tokens']:,} | {m['completion_tokens']:,} | {m['total_tokens']:,} | {avg_m:,.2f} | ${m['cost_usd']:.4f} |"
        )
    lines.append(
        f"| **Total** | **All Models** | **{tot_calls}** | **{tot_in:,}** | **{tot_out:,}** | **{tot_tok:,}** | **{avg_tok:,.2f}** | **${tot_cost:.4f}** |"
    )

    if eval_usage and eval_usage.get("totals", {}).get("calls", 0) > 0:
        et = eval_usage["totals"]
        lines.extend(
            [
                "",
                "## Evaluator Model Usage (Separate Post-Run Audit)",
                "",
                "| Provider | Model | Calls | Input Tokens | Output Tokens | Total Tokens | Est. Cost (USD) |",
                "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in eval_usage.get("models", []):
            lines.append(
                f"| {m['provider']} | `{m['model']}` | {m['calls']} | {m['prompt_tokens']:,} | {m['completion_tokens']:,} | {m['total_tokens']:,} | ${m['cost_usd']:.4f} |"
            )
        lines.append(
            f"| **Total** | **Evaluator** | **{et.get('calls', 0)}** | **{et.get('prompt_tokens', 0):,}** | **{et.get('completion_tokens', 0):,}** | **{et.get('total_tokens', 0):,}** | **${et.get('total_cost_usd', 0.0):.4f}** |"
        )

    out_md_path.parent.mkdir(parents=True, exist_ok=True)
    out_md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate agent output.csv and generate evaluation.md & usage_report.md.")
    parser.add_argument("--requests", type=Path, default=DEFAULT_REQUESTS)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_OUTPUT_CSV)
    parser.add_argument("--traces-dir", type=Path, default=DEFAULT_TRACES_DIR)
    parser.add_argument("--eval-md", type=Path, default=DEFAULT_EVAL_MD)
    parser.add_argument("--usage-json", type=Path, default=DEFAULT_USAGE_JSON)
    parser.add_argument("--usage-md", type=Path, default=DEFAULT_USAGE_MD)
    parser.add_argument("--eval-model", type=str, default=DEFAULT_EVAL_MODEL)
    parser.add_argument("--llm-judge", action="store_true", help="Enable Ollama LLM-as-a-judge review per case.")
    parser.add_argument("--case-ids", nargs="*", default=None)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    with args.requests.open("r", encoding="utf-8", newline="") as f:
        reqs = list(csv.DictReader(f))
    with args.output_csv.open("r", encoding="utf-8", newline="") as f:
        outs = {r["case_id"]: r for r in csv.DictReader(f)}

    if args.case_ids:
        wanted = set(args.case_ids)
        reqs = [r for r in reqs if r["case_id"] in wanted]
    if args.limit is not None:
        reqs = reqs[: args.limit]

    wh = DataWarehouse()
    source_dates = _load_valid_source_ids(DATASET_DIR)
    tracker = UsageTracker()
    client = OllamaClient(tracker=tracker) if args.llm_judge else None

    verdicts: list[dict[str, Any]] = []
    try:
        for idx, req in enumerate(reqs, 1):
            cid = req["case_id"]
            row = outs.get(cid)
            if not row:
                verdicts.append(
                    {
                        "case_id": cid,
                        "evidence_ok": False,
                        "reasoning_ok": False,
                        "decision_ok": False,
                        "verdict": "FAIL",
                        "reasons": ["Missing case_id row in output.csv"],
                        "steps_checked": ["row_presence"],
                        "llm_note": "",
                    }
                )
                continue

            trace_file = args.traces_dir / f"{cid}.json"
            trace = json.loads(trace_file.read_text(encoding="utf-8")) if trace_file.exists() else None
            det = evaluate_case_deterministic(req, row, wh, source_dates, trace)
            llm_note = ""
            if client is not None:
                llm_res = evaluate_case_llm(client, args.eval_model, req, row, det)
                llm_note = llm_res["note"]
                if det["verdict"] == "PASS" and llm_res["llm_verdict"] == "FAIL":
                    det["verdict"] = "WARN"
                    det["reasons"].append(f"LLM judge flagged semantic issue: {llm_note}")
                tracker.increment_requests(1)
            det["llm_note"] = llm_note
            verdicts.append(det)
            if idx % 25 == 0 or idx == len(reqs):
                print(f"Evaluated [{idx}/{len(reqs)}]", flush=True)
    finally:
        if client is not None:
            client.close()

    total = len(verdicts)
    passed = sum(1 for v in verdicts if v["verdict"] == "PASS")
    warned = sum(1 for v in verdicts if v["verdict"] == "WARN")
    failed = sum(1 for v in verdicts if v["verdict"] == "FAIL")
    ev_pass = sum(1 for v in verdicts if v["evidence_ok"])
    rs_pass = sum(1 for v in verdicts if v["reasoning_ok"])
    dc_pass = sum(1 for v in verdicts if v["decision_ok"])

    lines = [
        "# Agent Evaluation Report",
        "",
        f"- **Total scored requests evaluated:** {total}",
        f"- **PASS:** {passed} | **WARN:** {warned} | **FAIL:** {failed}",
        f"- **Dimension pass rates:** Evidence {ev_pass}/{total}, Reasoning {rs_pass}/{total}, Decision {dc_pass}/{total}",
        "",
        "## Per-Case Verdicts",
        "",
        "| Case ID | Verdict | Evidence | Reasoning | Decision | Steps Checked | Reason / Notes |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for v in verdicts:
        reason_txt = "; ".join(v["reasons"]) if v["reasons"] else (v["llm_note"] or "All cutoff, citation, metric, and budget checks passed.")
        reason_txt = reason_txt.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| `{v['case_id']}` | **{v['verdict']}** | {'PASS' if v['evidence_ok'] else 'FAIL'} | {'PASS' if v['reasoning_ok'] else 'FAIL'} | {'PASS' if v['decision_ok'] else 'FAIL'} | {', '.join(v['steps_checked'])} | {reason_txt} |"
        )

    args.eval_md.parent.mkdir(parents=True, exist_ok=True)
    args.eval_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_usage_report(args.usage_json, args.usage_md, tracker.summary() if args.llm_judge else None)
    print(f"Wrote {args.eval_md} ({passed}/{total} PASS) and {args.usage_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
