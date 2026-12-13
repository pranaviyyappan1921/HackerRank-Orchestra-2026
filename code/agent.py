"""Tool-calling marketing budget & creative strategy agent powered by local Ollama."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from llm_client import DEFAULT_TEXT_MODEL, OllamaClient
from tools import DataWarehouse, _clean_num


SYSTEM_PROMPT = """You are a senior performance marketing strategist agent.
You must solve the client's marketing request strictly using evidence available on or before the request's `as_of` cutoff date.

CRITICAL RULES:
1. Never use or cite evidence with `reported_on > as_of`, `delivery_date > as_of`, or `effective_on > as_of`.
2. Only fund placements where `eligible_scope == true`, `secondary.meets_limit == true`, and primary status is confirmed (or projected if question specifies a block projection). Never exceed `budget_usd`, `scope_max_spend_usd`, or active `ad_limit.max_spend_usd`. Leave unsupported spend in `unallocated_budget_usd`.
3. Never invent IDs, numbers, timestamps, or copy lines. Cite exact `source_id` values (`case_XX`, `scope_XX`, `delivery_XX`, `outcome-report_XX`, `secondary-report_XX`, `ad-limit_XX`, `ab-test_XX`, `video-segment_XX`, `ad_XX`) from tool outputs.
4. For A/B comparisons (`comparisons_json`):
   - Completed tests (`status: "analyzed"`): use recorded `comparison_id` and `arms`, list `varied` and `held_fixed` accurately. Only credit a single creative element if the comparison held audience, placement, offer, and copy fixed; if multiple things varied (e.g., flavor AND composition), say so! If an arm spans multiple deliveries, check `assignment_method` before pooling.
   - Proposed tests (`status: "proposed"`, `comparison_id: null`): specify `arms`, `varied`, `held_fixed`, `decision_rule`. If the request specifies test prices/fees, include `estimated_cost_usd`, `available_for_test_usd` (= `unallocated_budget_usd` after rollout), and `fits_budget` (boolean). If the request specifies a deadline for using the test result, include `fits_deadline` (boolean) accounting for delivery + reporting time.
5. For creative edits (`creative_recommendations_json`): include `ad_variant_id` (or `null` for a new creative brief), `element`, `proposed_change`, and when applicable `reference` (exact copy line, image detail, or video timestamp `MM:SS–MM:SS`), `reason`, and `source_id`.
6. Peer ads (`ad_source == "peer"`): use for creative inspiration; NEVER use peer performance as a direct benchmark unless goal, audience, and measurement window are comparable.

Respond ONLY with valid JSON."""


def _compact_evidence(ev: dict[str, Any]) -> dict[str, Any]:
    """Build a token-efficient summary of case evidence for the agent prompt."""
    elig_candidates = []
    inelig_scopes = [
        {"scope_id": s["scope_id"], "region": s["region"], "eligible": False}
        for s in ev["scopes"]
        if not s["eligible"]
    ]

    for c in ev["candidates"]:
        if not c["eligible_scope"]:
            continue
        p = c["primary"]
        s = c["secondary"]
        item: dict[str, Any] = {
            "ad": c["ad_variant_id"],
            "scope": c["scope_id"],
            "region": c["scope_region"],
            "lang": c["scope_language"],
            "scope_cap": c["scope_max_spend_usd"],
            "dels": c["delivery_ids"],
            "spend": c["spend_usd"],
            "outcomes": c["qualifying_outcomes"],
            "primary": f"{p['name']}={p['value']} ({p['status']})",
            "secondary": f"{s['name']}={s['value']}% ({s['status']}, {s['operator']}{s['limit']}%, meets_limit={s['meets_limit']}, {s['numerator']}/{s['denominator']})",
        }
        if c.get("projected_block_outcomes") is not None:
            item["proj_block_outcomes"] = c["projected_block_outcomes"]
        if c["primary"].get("net_value_per_dollar") is not None:
            item["net_per_dollar"] = c["primary"]["net_value_per_dollar"]
        if c.get("outcome_report"):
            item["out_rep"] = c["outcome_report"]["report_id"]
            if c["outcome_report"].get("measurement_definition"):
                item["out_note"] = c["outcome_report"]["measurement_definition"][:140]
        if c.get("secondary_report"):
            item["sec_rep"] = c["secondary_report"]["report_id"]
        if c.get("ad_limit"):
            lim = c["ad_limit"]
            item["ad_limit"] = {
                "id": lim["limit_id"],
                "max_usd": lim["max_spend_usd"],
                "rem_cap": lim["remaining_capacity"],
                "reason": lim["reason"],
            }
        if c.get("sub_deliveries"):
            item["sub_dels"] = [
                {
                    "del": sd["delivery_id"],
                    "spend": sd["spend_usd"],
                    "outcomes": sd["qualifying_outcomes"],
                    "sec": f"{sd['secondary'].get('numerator')}/{sd['secondary'].get('denominator')} ({sd['secondary'].get('value')}%)",
                }
                for sd in c["sub_deliveries"]
            ]
        elig_candidates.append(item)

    return {
        "case_id": ev["case_id"],
        "as_of": ev["as_of"],
        "deadline": ev["decision_deadline"],
        "budget_usd": ev["budget_usd"],
        "objective": ev["objective"],
        "outcome_val": ev["outcome_value_usd"],
        "incentive": ev["incentive_cost_usd"],
        "sec_rule": ev["secondary_rule"],
        "ineligible_scopes": inelig_scopes,
        "candidates": elig_candidates,
        "future_limits_hidden": ev["future_unapproved_limits_count"],
    }


def _format_decision_metrics(ev: dict[str, Any], per_ad_contrib: dict[str, Any] | None = None) -> list[dict[str, Any]]:
    """Format decision_metrics_json deterministically for all eligible-scope candidates."""
    out: list[dict[str, Any]] = []
    incentive = float(ev.get("incentive_cost_usd") or 0.0)
    for c in ev["candidates"]:
        if not c["eligible_scope"]:
            continue
        p = dict(c["primary"])
        aid = c["ad_variant_id"]
        if per_ad_contrib and aid in per_ad_contrib and ev.get("objective") == "net_value" and p.get("status") in ("unavailable", "confirmed") and c["qualifying_outcomes"] is not None:
            try:
                contrib = float(per_ad_contrib[aid])
                spend = float(c["spend_usd"])
                p["value"] = round(int(c["qualifying_outcomes"]) * (contrib - incentive) - spend, 2)
                p["status"] = "confirmed"
            except Exception:
                pass
        s = c["secondary"]
        sec_obj: dict[str, Any] = {
            "name": s["name"],
            "value": s["value"],
            "unit": s["unit"],
            "status": s["status"],
            "operator": s["operator"],
            "limit": s["limit"],
            "meets_limit": s["meets_limit"],
        }
        if s.get("numerator") is not None:
            sec_obj["numerator"] = s["numerator"]
        if s.get("denominator") is not None:
            sec_obj["denominator"] = s["denominator"]

        dm_entry: dict[str, Any] = {
            "ad_variant_id": c["ad_variant_id"],
            "scope": {"scope_id": c["scope_id"]},
            "spend_usd": c["spend_usd"],
            "qualifying_outcomes": c["qualifying_outcomes"],
            "primary": {
                "name": p["name"],
                "value": p["value"],
                "unit": p["unit"],
                "status": p["status"],
            },
            "secondary": sec_obj,
        }
        out.append(dm_entry)
    return out


class CampaignAgent:
    """Multi-step tool-calling agent for campaign budget & creative decisions."""

    def __init__(
        self,
        warehouse: DataWarehouse,
        client: OllamaClient,
        model: str = DEFAULT_TEXT_MODEL,
        trace_dir: Path | None = None,
    ) -> None:
        self.wh = warehouse
        self.client = client
        self.model = model
        self.trace_dir = trace_dir

    def run_case(self, request: dict[str, Any]) -> dict[str, Any]:
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]

        trace: dict[str, Any] = {
            "case_id": case_id,
            "campaign_id": campaign_id,
            "as_of": as_of,
            "model": self.model,
            "steps": [],
        }

        # Step 1: Retrieve core brief & cutoff-filtered performance evidence
        brief = self.wh.get_campaign_brief(campaign_id)
        evidence = self.wh.get_case_evidence(request)
        compact_ev = _compact_evidence(evidence)
        all_del_ids = [d["delivery_id"] for d in evidence["delivery_records"]]
        elig_ad_ids = sorted({c["ad_variant_id"] for c in evidence["candidates"] if c["eligible_scope"]})

        # Peek availability flags (so agent knows which investigation tools have data)
        ab_avail = self.wh.get_ab_comparisons(campaign_id, case_id, as_of, all_del_ids)
        vsm_avail = self.wh.get_video_segments(all_del_ids, as_of)
        vsm_segs = vsm_avail["segments"]
        creative_avail = self.wh.get_creative_and_peer_context(campaign_id, elig_ad_ids, as_of)

        trace["steps"].append(
            {
                "step": "initial_retrieval",
                "tools": ["get_campaign_brief", "get_case_evidence"],
                "eligible_candidates": len(compact_ev["candidates"]),
                "ab_tests_available": len(ab_avail),
                "video_segments_available": len(vsm_segs),
                "peer_ads_available": len(creative_avail["peer_creatives"]),
            }
        )

        # Step 2: Agent Turn 1 — Decide whether deeper tools are needed and parse special allocation rules
        prelim_t1 = self._run_solver(request, evidence, {})
        turn1_prompt = (
            f"REQUEST:\n{json.dumps({'case_id': case_id, 'question': request['question'], 'as_of': as_of, 'deadline': request.get('decision_deadline'), 'budget_usd': evidence['budget_usd'], 'objective': request['objective']}, ensure_ascii=False)}\n\n"
            f"BRIEF: {brief['content'][:450]}\n\n"
            f"EVIDENCE:\n{json.dumps(compact_ev, ensure_ascii=False)}\n\n"
            f"VERIFIED ALLOCATION (default constraints):\n{json.dumps(prelim_t1, ensure_ascii=False)}\n\n"
            f"TOOLS AVAILABLE: ab_tests={len(ab_avail)}, video_segments={len(vsm_segs)}, creatives={len(creative_avail['campaign_creatives'])}, peers={len(creative_avail['peer_creatives'])}\n\n"
            "Return JSON:\n"
            "{\n"
            '  "action": "call_tools" | "finalize",\n'
            '  "requested_tools": [], // subset of ["get_ab_comparisons","get_video_segments","get_creative_and_peer_context"] ONLY if needed for this question\n'
            '  "allocation_params": {\n'
            '    "exclusive_block": false, // true if question says "at most one block/booking/reservation", "full-budget alternatives", or "book just one"\n'
            '    "allow_projected": false, // true if question asks to project outcomes/value from signed block quotes or reservation prices\n'
            '    "per_ad_contribution": {}, // IMPORTANT: extract {"ad_XX": number} if question states per-ad contribution (e.g. "$22 for ad_09 and $25 for ad_11", checking effective date <= as_of)\n'
            '    "excluded_pairs": [] // [["ad_XX", "scope_YY"]] if creative/question disqualifies a specific pair\n'
            '  },\n'
            '  // ONLY if action=="finalize":\n'
            '  "creative_recommendations": [], // [] unless question asks for creative edit/idea\n'
            '  "comparisons": [], // [] unless question asks for A/B analysis or test design\n'
            '  "evidence_refs": [{"source_id": "...", "detail": "..."}],\n'
            '  "rationale": "2-3 concise sentences explaining the VERIFIED ALLOCATION (only cite funded ads and exact numbers/limits above)."\n'
            "}"
        )

        msgs1 = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": turn1_prompt},
        ]
        t1_out, t1_usage = self.client.chat_json(self.model, msgs1, temperature=0.0, num_ctx=4096, num_predict=500)
        trace["steps"].append({"step": "agent_turn_1", "usage": t1_usage, "response": t1_out})

        requested_tools = t1_out.get("requested_tools") or []
        alloc_params = t1_out.get("allocation_params") or {}

        # Invoke inspection tools when requested by LLM or when directly relevant evidence exists for question
        q_low = request["question"].lower()
        has_direct_ab = any(a.get("directly_linked_to_case") for a in ab_avail)
        need_ab = bool(ab_avail) and (
            "get_ab_comparisons" in requested_tools
            or has_direct_ab
            or any(k in q_low for k in ("a/b", "ab ", "comparison", "completed test", "finished test"))
        )
        need_vid = bool(vsm_segs) and (
            "get_video_segments" in requested_tools
            or any(k in q_low for k in ("timestamp", "video", "opening", "segment", "playback", "hook"))
        )
        need_cr = ("get_creative_and_peer_context" in requested_tools) or any(
            k in q_low for k in ("creative", "copy", "image", "still", "video", "peer", "cta", "headline", "language", "sentence", "edit", "propose", "sketch", "draft", "test", "new ad", "brief")
        )

        # If Turn 1 finalized but updated allocation_params (changing the verified allocation), run a quick synthesis turn so rationale matches!
        prelim_post_t1 = self._run_solver(request, evidence, alloc_params)
        alloc_changed = prelim_post_t1["allocations"] != prelim_t1["allocations"]
        final_payload = t1_out
        if t1_out.get("action") == "call_tools" or need_ab or need_vid or need_cr or alloc_changed:
            tool_bundle: dict[str, Any] = {}
            called: list[str] = []
            if need_ab or "get_ab_comparisons" in requested_tools:
                tool_bundle["ab_comparisons"] = ab_avail
                called.append("get_ab_comparisons")
            if need_vid or "get_video_segments" in requested_tools:
                tool_bundle["video_segments"] = vsm_avail
                called.append("get_video_segments")
            if need_cr or "get_creative_and_peer_context" in requested_tools:
                cr_out = dict(creative_avail)
                if not any(w in q_low for w in ("peer", "competitor", "benchmark", "similar company", "borrow", "another brand")):
                    cr_out["peer_creatives"] = []
                tool_bundle["creatives_and_peers"] = cr_out
                called.append("get_creative_and_peer_context")

            prelim_alloc = prelim_post_t1
            tool_bundle["preliminary_verified_allocation"] = prelim_alloc
            called.append("solve_verified_allocations")

            has_ab_records = bool(tool_bundle.get("ab_comparisons"))
            if has_ab_records:
                ab_instruction = (
                    "- `ab_comparisons` has completed test record(s). Include a `status: 'analyzed'` entry for each `comparison_id` "
                    "(reporting BOTH arms' spend, outcomes/CPO, secondary rate, and explicitly checking `changed_element` to flag if multiple factors varied and confounded a single-element claim), "
                    "IN ADDITION TO any `status: 'proposed'` future test.\n"
                    '  1) Completed: {"status":"analyzed","comparison_id":"<exact comparison_id from ab_comparisons>","arms":["arm_01","arm_02"],"varied":["..."],"held_fixed":["..."],"finding":"..."}\n'
                    '  2) Future test: {"status":"proposed","comparison_id":null,"arms":["A: ...","B: ..."],"varied":["..."],"held_fixed":["..."],"decision_rule":"..."}\n'
                )
            else:
                ab_instruction = (
                    "- NO completed `ab_tests` record exists for this case. Do NOT emit `status: 'analyzed'` and NEVER invent an `ab-test_...` ID! "
                    "Only emit `status: 'proposed'` if the question asks to propose/design/sketch a future test:\n"
                    '  Future test: {"status":"proposed","comparison_id":null,"arms":["A: ...","B: ..."],"varied":["..."],"held_fixed":["..."],"decision_rule":"..."}\n'
                )

            turn2_prompt = (
                f"REQUEST: {json.dumps({'case_id': case_id, 'question': request['question'], 'as_of': as_of, 'deadline': request.get('decision_deadline'), 'budget_usd': evidence['budget_usd'], 'objective': request['objective'], 'sec_rule': evidence['secondary_rule']}, ensure_ascii=False)}\n\n"
                f"CANDIDATES: {json.dumps(compact_ev['candidates'], ensure_ascii=False)}\n\n"
                f"TOOL RESULTS ({', '.join(called)}):\n{json.dumps(tool_bundle, ensure_ascii=False)}\n\n"
                "Synthesize the final plan strictly from the facts above.\n"
                "Format rules:\n"
                "- Leave `creative_recommendations: []` and `comparisons: []` unless the question asks for creative edits/ideas, A/B analysis, or a follow-up test.\n"
                + ab_instruction
                + "  (MANDATORY if question states any test price/fee/per-arm media cost: include `estimated_cost_usd` = sum of BOTH arms + one-time fees, `available_for_test_usd`, `fits_budget`. Add `fits_deadline` ONLY if question gives a test deadline. Never put null placeholders.)\n"
                "- When `video_segments` is provided, look at `peak_cta_segment` (highest `cta_clicks_per_100_starts`) vs `opening_segment`, and cite `peak_cta_segment`'s exact `timestamp_range` and `segment_report_id`.\n"
                "- `creative_recommendations` items: {\"ad_variant_id\":\"ad_XX\"|null,\"element\":\"...\",\"proposed_change\":\"...\",\"reference\":\"...\",\"reason\":\"...\",\"source_id\":\"<exact ID like ad_XX, video-segment_XX, or ab-test_XX>\"}\n"
                "  (Use existing `ad_XX` for `ad_variant_id` when editing an existing ad; use `null` ONLY for a brand-new creative brief. Never invent `source_id`s.)\n"
                "- Note: in `preliminary_verified_allocation`, funded ads ALREADY have `meets_limit=true`. Never claim a funded ad failed its secondary limit.\n"
                "Return valid JSON:\n"
                "{\n"
                '  "allocation_params": {"exclusive_block": false, "allow_projected": false, "per_ad_contribution": {}, "excluded_pairs": []},\n'
                '  "creative_recommendations": [...],\n'
                '  "comparisons": [...],\n'
                '  "evidence_refs": [{"source_id": "...", "detail": "..."}],\n'
                '  "rationale": "2-4 sentences accurately explaining funded/unfunded ads, secondary limits, and creative/test decisions."\n'
                "}"
            )
            msgs2 = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": turn2_prompt},
            ]
            t2_out, t2_usage = self.client.chat_json(self.model, msgs2, temperature=0.0, num_ctx=4096, num_predict=750)
            trace["steps"].append({"step": "agent_turn_2", "tools_executed": called, "usage": t2_usage, "response": t2_out})
            final_payload = t2_out
            if t2_out.get("allocation_params"):
                alloc_params = t2_out["allocation_params"]

        # Step 3: Deterministic verification & budget solver
        verified_alloc = self._run_solver(request, evidence, alloc_params)
        decision_metrics = _format_decision_metrics(evidence, alloc_params.get("per_ad_contribution"))
        trace["steps"].append({"step": "deterministic_verification", "allocation_params": alloc_params, "result": verified_alloc})

        # Normalize and sanitize output JSON arrays
        valid_ab_ids = {a["comparison_id"] for a in ab_avail}
        valid_src_ids = self._collect_valid_source_ids(evidence, ab_avail, vsm_segs, creative_avail)
        cr_recs = self._sanitize_creative_recs(self._normalize_list(final_payload.get("creative_recommendations")), valid_src_ids, case_id)
        unalloc = verified_alloc["unallocated_budget_usd"]
        comps = self._sanitize_comparisons(self._normalize_list(final_payload.get("comparisons")), unalloc, valid_ab_ids)
        ev_refs = self._sanitize_evidence_refs(self._normalize_list(final_payload.get("evidence_refs")), valid_src_ids)
        if not ev_refs:
            ev_refs = self._fallback_evidence_refs(evidence)

        rationale = str(final_payload.get("rationale") or "").strip()
        if not rationale:
            rationale = "Allocations follow eligible scopes, confirmed metrics, and secondary limits at cutoff."
        rationale = re.sub(r"\s+", " ", rationale)

        record = {
            "case_id": case_id,
            "allocations_json": json.dumps(verified_alloc["allocations"], separators=(",", ":"), ensure_ascii=False),
            "unallocated_budget_usd": str(unalloc),
            "decision_metrics_json": json.dumps(decision_metrics, separators=(",", ":"), ensure_ascii=False),
            "creative_recommendations_json": json.dumps(cr_recs, separators=(",", ":"), ensure_ascii=False),
            "comparisons_json": json.dumps(comps, separators=(",", ":"), ensure_ascii=False),
            "evidence_refs_json": json.dumps(ev_refs, separators=(",", ":"), ensure_ascii=False),
            "rationale": rationale,
        }

        if self.trace_dir is not None:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
            trace["final_record"] = record
            (self.trace_dir / f"{case_id}.json").write_text(
                json.dumps(trace, indent=2, ensure_ascii=False), encoding="utf-8"
            )

        return record

    def _run_solver(self, request: dict[str, Any], evidence: dict[str, Any], alloc_params: dict[str, Any]) -> dict[str, Any]:
        excl_raw = alloc_params.get("excluded_pairs") or []
        excl_pairs: list[tuple[str, str]] = []
        for item in excl_raw:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                excl_pairs.append((str(item[0]), str(item[1])))
        per_ad = alloc_params.get("per_ad_contribution") or None
        if isinstance(per_ad, dict) and per_ad:
            cleaned_per_ad: dict[str, float] = {}
            for k, v in per_ad.items():
                try:
                    cleaned_per_ad[str(k)] = float(v)
                except Exception:
                    pass
            per_ad = cleaned_per_ad or None
        else:
            per_ad = None

        return self.wh.solve_verified_allocations(
            request=request,
            evidence=evidence,
            exclusive_block=bool(alloc_params.get("exclusive_block", False)),
            per_ad_contribution=per_ad,
            allow_projected=bool(alloc_params.get("allow_projected", False)),
            excluded_pairs=excl_pairs,
        )

    @staticmethod
    def _collect_valid_source_ids(
        ev: dict[str, Any],
        ab_avail: list[dict[str, Any]],
        vsm_segs: list[dict[str, Any]],
        creative_avail: dict[str, Any],
    ) -> set[str]:
        ids: set[str] = {ev["case_id"], ev["campaign_id"]}
        for s in ev["scopes"]:
            ids.add(s["scope_id"])
        for d in ev["delivery_records"]:
            ids.add(d["delivery_id"])
            ids.add(d["ad_variant_id"])
            if d.get("outcome_report"):
                ids.add(d["outcome_report"]["report_id"])
            if d.get("secondary_report"):
                ids.add(d["secondary_report"]["report_id"])
            if d.get("ad_limit"):
                ids.add(d["ad_limit"]["limit_id"])
            for f in d.get("funnel_reports") or []:
                ids.add(f["report_id"])
        for a in ab_avail:
            ids.add(a["comparison_id"])
            for arm in a.get("arms") or []:
                for k in ("delivery_id", "ad_id", "outcome_report_id", "secondary_report_id"):
                    if arm.get(k):
                        ids.add(arm[k])
        for v in vsm_segs:
            ids.add(v["segment_report_id"])
            if v.get("delivery_id"):
                ids.add(v["delivery_id"])
        for cr in creative_avail.get("campaign_creatives", []) + creative_avail.get("peer_creatives", []):
            ids.add(cr["ad_id"])
        return ids

    @staticmethod
    def _sanitize_creative_recs(recs: list[dict[str, Any]], valid_ids: set[str], case_id: str) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for r in recs:
            obj = dict(r)
            sid = obj.get("source_id")
            if sid and sid not in valid_ids:
                aid = obj.get("ad_variant_id")
                obj["source_id"] = aid if (aid and aid in valid_ids) else case_id
            out.append(obj)
        return out

    @staticmethod
    def _sanitize_evidence_refs(refs: list[dict[str, Any]], valid_ids: set[str]) -> list[dict[str, Any]]:
        return [r for r in refs if r.get("source_id") in valid_ids]

    @staticmethod
    def _normalize_list(val: Any) -> list[dict[str, Any]]:
        if not isinstance(val, list):
            return []
        return [item for item in val if isinstance(item, dict)]

    @staticmethod
    def _sanitize_comparisons(comps: list[dict[str, Any]], unalloc: Any, valid_ab_ids: set[str] | None = None) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        valid_ids = valid_ab_ids or set()
        for c in comps:
            obj = {k: v for k, v in c.items() if v is not None or k == "comparison_id"}
            st = obj.get("status")
            if st not in ("analyzed", "proposed"):
                st = "analyzed" if (obj.get("comparison_id") in valid_ids) else "proposed"
                obj["status"] = st
            arms = obj.get("arms")
            if isinstance(arms, list):
                norm_arms: list[str] = []
                for a in arms:
                    if isinstance(a, str):
                        norm_arms.append(a)
                    elif isinstance(a, dict):
                        norm_arms.append(str(a.get("arm_id") or a.get("ad_id") or json.dumps(a, ensure_ascii=False)))
                obj["arms"] = norm_arms
            if st == "analyzed":
                cid_ab = obj.get("comparison_id")
                if not cid_ab or cid_ab not in valid_ids:
                    # Do not allow fabricated analyzed comparison_id; convert to proposed if decision_rule present, else skip
                    if obj.get("decision_rule"):
                        obj["status"] = "proposed"
                        obj["comparison_id"] = None
                    else:
                        continue
                else:
                    obj.pop("decision_rule", None)
                    obj.pop("estimated_cost_usd", None)
                    obj.pop("available_for_test_usd", None)
                    obj.pop("fits_budget", None)
                    obj.pop("fits_deadline", None)
            if obj.get("status") == "proposed":
                obj["comparison_id"] = None
                if "estimated_cost_usd" in obj and obj["estimated_cost_usd"] is not None:
                    obj["available_for_test_usd"] = unalloc
                    try:
                        obj["fits_budget"] = float(unalloc) >= float(obj["estimated_cost_usd"])
                    except Exception:
                        pass
            cleaned.append(obj)
        return cleaned

    @staticmethod
    def _fallback_evidence_refs(ev: dict[str, Any]) -> list[dict[str, Any]]:
        refs: list[dict[str, Any]] = [
            {"source_id": ev["case_id"], "detail": f"Objective {ev['objective']}, budget ${ev['budget_usd']}, cutoff {ev['as_of']}."}
        ]
        for c in ev["candidates"]:
            if not c["eligible_scope"]:
                continue
            if c.get("outcome_report"):
                refs.append({"source_id": c["outcome_report"]["report_id"], "detail": f"Outcome count for {c['ad_variant_id']} in {c['scope_id']}."})
            if c.get("secondary_report"):
                refs.append({"source_id": c["secondary_report"]["report_id"], "detail": f"Secondary metric for {c['ad_variant_id']} in {c['scope_id']}."})
        return refs[:12]
