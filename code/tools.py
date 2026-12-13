"""Evidence retrieval, cutoff filtering, creative/A-B lookup, and verified allocation tools."""

from __future__ import annotations

import json
import math
import re
import sqlite3
from pathlib import Path
from typing import Any

from media_analyzer import load_media_catalog


REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"


def _num_suffix(identifier: str) -> int:
    m = re.search(r"(\d+)$", identifier or "")
    return int(m.group(1)) if m else 0


def _clean_num(val: float | int | None) -> int | float | None:
    if val is None:
        return None
    if isinstance(val, int):
        return val
    if abs(val - round(val)) < 1e-6:
        return int(round(val))
    return round(val, 2)


def _fmt_ts_range(start_ms: int, end_ms: int) -> str:
    def _one(ms: int) -> str:
        s = ms / 1000.0
        mins = int(s // 60)
        rem = s - mins * 60
        if abs(rem - round(rem)) < 0.05:
            return f"{mins:02d}:{int(round(rem)):02d}"
        return f"{mins:02d}:{rem:04.1f}"

    return f"{_one(start_ms)}–{_one(end_ms)}"


class DataWarehouse:
    """Read-only interface over the marketing dataset SQLite databases, briefs, and media cache."""

    def __init__(self, dataset_dir: Path = DATASET_DIR) -> None:
        self.dataset_dir = dataset_dir
        self._briefs_by_campaign = self._load_briefs()
        self._media_catalog = load_media_catalog()

    def reload_media_catalog(self) -> None:
        self._media_catalog = load_media_catalog()

    def _conn(self, name: str) -> sqlite3.Connection:
        p = self.dataset_dir / f"{name}.sqlite"
        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con

    def _load_briefs(self) -> dict[str, dict[str, str]]:
        briefs: dict[str, dict[str, str]] = {}
        for md_file in sorted((self.dataset_dir / "campaign_briefs").glob("*.md")):
            text = md_file.read_text(encoding="utf-8")
            m = re.search(r"Campaign ID\*\*\s+`([^`]+)`", text)
            if m:
                cid = m.group(1).strip()
                briefs[cid] = {"file": md_file.name, "campaign_id": cid, "content": text}
        return briefs

    # ------------------------------------------------------------------
    # Tool 1: get_campaign_brief
    # ------------------------------------------------------------------
    def get_campaign_brief(self, campaign_id: str) -> dict[str, Any]:
        brief = self._briefs_by_campaign.get(campaign_id)
        if not brief:
            return {"campaign_id": campaign_id, "found": False, "content": ""}
        return {"campaign_id": campaign_id, "found": True, "file": brief["file"], "content": brief["content"]}

    # ------------------------------------------------------------------
    # Tool 2: get_case_evidence (scopes, deliveries, reports, ad_limits)
    # ------------------------------------------------------------------
    def get_case_evidence(self, request: dict[str, Any]) -> dict[str, Any]:
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]
        objective = request["objective"]
        success_event = request["success_event"]
        outcome_val = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") not in ("", None) else None
        incentive_cost = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") not in ("", None) else 0.0
        sec_metric = request["secondary_metric"]
        sec_op = request["secondary_operator"]
        sec_limit = float(request["secondary_limit_pct"])
        question_text = request.get("question") or ""
        q_contrib_terms = self._extract_question_contributions(question_text, as_of)

        with (
            self._conn("case_scopes") as c_cs,
            self._conn("delivery_report") as c_del,
            self._conn("ads") as c_ads,
            self._conn("outcome_reports") as c_out,
            self._conn("secondary_reports") as c_sec,
            self._conn("ad_limits") as c_lim,
        ):
            scopes = [dict(r) for r in c_cs.execute("SELECT * FROM case_scopes WHERE case_id = ?", (case_id,)).fetchall()]
            scope_ids = [s["scope_id"] for s in scopes]
            scope_map = {s["scope_id"]: s for s in scopes}

            ads_rows = [dict(r) for r in c_ads.execute("SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()]
            ads_map = {a["ad_id"]: a for a in ads_rows}

            if not scope_ids:
                deliveries = []
            else:
                ph = ",".join("?" * len(scope_ids))
                deliveries = [
                    dict(r)
                    for r in c_del.execute(
                        f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ?",
                        (*scope_ids, as_of),
                    ).fetchall()
                ]

            del_ids = [d["delivery_id"] for d in deliveries]
            out_by_del: dict[str, list[dict[str, Any]]] = {}
            sec_by_del: dict[str, list[dict[str, Any]]] = {}
            if del_ids:
                ph_d = ",".join("?" * len(del_ids))
                for r in c_out.execute(
                    f"SELECT * FROM outcome_reports WHERE delivery_id IN ({ph_d}) AND reported_on <= ?",
                    (*del_ids, as_of),
                ).fetchall():
                    out_by_del.setdefault(r["delivery_id"], []).append(dict(r))
                for r in c_sec.execute(
                    f"SELECT * FROM secondary_reports WHERE delivery_id IN ({ph_d}) AND reported_on <= ?",
                    (*del_ids, as_of),
                ).fetchall():
                    sec_by_del.setdefault(r["delivery_id"], []).append(dict(r))

            # Ad limits visible and effective by as_of
            limits_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
            all_visible_limits: list[dict[str, Any]] = []
            if scope_ids:
                ph = ",".join("?" * len(scope_ids))
                lim_rows = [
                    dict(r)
                    for r in c_lim.execute(
                        f"SELECT * FROM ad_limits WHERE scope_id IN ({ph}) AND reported_on <= ? AND effective_on <= ?",
                        (*scope_ids, as_of, as_of),
                    ).fetchall()
                ]
                for lr in lim_rows:
                    all_visible_limits.append(lr)
                    key = (lr["scope_id"], lr["ad_id"])
                    prev = limits_by_pair.get(key)
                    if prev is None or (lr["effective_on"], lr["reported_on"], _num_suffix(lr["limit_id"])) > (
                        prev["effective_on"],
                        prev["reported_on"],
                        _num_suffix(prev["limit_id"]),
                    ):
                        limits_by_pair[key] = lr

            # Also check future / unapproved ad_limits just for diagnostic awareness (not used for decisions)
            future_limits: list[dict[str, Any]] = []
            if scope_ids:
                ph = ",".join("?" * len(scope_ids))
                for r in c_lim.execute(
                    f"SELECT limit_id, scope_id, ad_id, max_spend_usd, effective_on, reported_on, reason FROM ad_limits WHERE scope_id IN ({ph}) AND (reported_on > ? OR effective_on > ?)",
                    (*scope_ids, as_of, as_of),
                ).fetchall():
                    future_limits.append(dict(r))

        # Group deliveries by (ad_id, scope_id) AND compute per-delivery metrics
        delivery_records: list[dict[str, Any]] = []
        grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}

        for d in deliveries:
            did = d["delivery_id"]
            sid = d["scope_id"]
            aid = d["ad_id"]
            scope = scope_map[sid]
            ad = ads_map.get(aid, {})

            # Pick latest outcome report visible by as_of (stage='outcome' preferred, matching success_event)
            outs = out_by_del.get(did, [])
            outcome_stage = [o for o in outs if o["stage"] == "outcome" and o["event"] == success_event]
            if not outcome_stage:
                outcome_stage = [o for o in outs if o["stage"] == "outcome"]
            outcome_stage.sort(key=lambda o: (o["reported_on"], _num_suffix(o["report_id"])), reverse=True)
            latest_out = outcome_stage[0] if outcome_stage else None
            funnel_outs = [o for o in outs if o["stage"] == "funnel"]

            if latest_out is None:
                p_status = "unavailable"
                q_outcomes = None
            elif latest_out["count"] is None or (latest_out["settles_on"] and latest_out["settles_on"] > as_of):
                p_status = "pending"
                q_outcomes = None
            elif "partial" in (latest_out["measurement_definition"] or "").lower():
                p_status = "partial_window"
                q_outcomes = int(latest_out["count"])
            else:
                p_status = "confirmed"
                q_outcomes = int(latest_out["count"])

            # Secondary report
            secs = [s for s in sec_by_del.get(did, []) if s["metric"] == sec_metric]
            if not secs:
                secs = sec_by_del.get(did, [])
            secs.sort(key=lambda s: (s["reported_on"], _num_suffix(s["report_id"])), reverse=True)
            latest_sec = secs[0] if secs else None

            if latest_sec is None:
                s_status = "unavailable"
                s_num = None
                s_den = None
                s_val = None
                meets_limit = None
                max_tol = None
            elif latest_sec["numerator"] is None or (latest_sec["settles_on"] and latest_sec["settles_on"] > as_of):
                s_status = "pending"
                s_num = None
                s_den = latest_sec["denominator"]
                s_val = None
                meets_limit = None
                max_tol = math.floor(s_den * sec_limit / 100.0) if (s_den and sec_op == "<=") else None
            elif not latest_sec["denominator"]:
                s_status = "unavailable"
                s_num = latest_sec["numerator"]
                s_den = latest_sec["denominator"]
                s_val = None
                meets_limit = None
                max_tol = None
            else:
                s_status = "confirmed"
                s_num = int(latest_sec["numerator"])
                s_den = int(latest_sec["denominator"])
                s_val = round(s_num / s_den * 100.0, 2)
                meets_limit = (s_val <= sec_limit) if sec_op == "<=" else (s_val >= sec_limit)
                max_tol = math.floor(s_den * sec_limit / 100.0) if sec_op == "<=" else math.ceil(s_den * sec_limit / 100.0)

            spend = float(d["spend_usd"])
            lim = limits_by_pair.get((sid, aid))
            rec = {
                "delivery_id": did,
                "scope_id": sid,
                "ad_variant_id": aid,
                "ad_source": ad.get("ad_source", "campaign"),
                "brand": ad.get("brand", ""),
                "delivery_date": d["delivery_date"],
                "impressions": d["impressions"],
                "clicks": d["clicks"],
                "interactions": d["interactions"],
                "video_starts": d["video_starts"],
                "spend_usd": _clean_num(spend),
                "qualifying_outcomes": q_outcomes,
                "eligible_scope": bool(scope["eligible"]),
                "scope_region": scope["region"],
                "scope_country": scope["country"],
                "scope_language": scope["language"],
                "scope_platform": scope["platform"],
                "scope_channel": scope["channel"],
                "scope_device": scope["device"],
                "scope_os": scope["os"],
                "scope_audience": scope["audience"],
                "scope_max_spend_usd": _clean_num(scope["max_spend_usd"]),
                "ad_limit": lim,
                "outcome_report": latest_out,
                "funnel_reports": funnel_outs,
                "secondary_report": latest_sec,
                "primary": self._compute_primary_metric(
                    objective, p_status, spend, q_outcomes, q_contrib_terms.get(aid, outcome_val), incentive_cost, lim
                ),
                "secondary": {
                    "name": latest_sec["metric"] if latest_sec else sec_metric,
                    "value": s_val,
                    "unit": "percent",
                    "status": s_status,
                    "operator": sec_op,
                    "limit": _clean_num(sec_limit),
                    "meets_limit": meets_limit,
                    "numerator": s_num,
                    "denominator": s_den,
                    "max_tolerated_numerator": max_tol,
                    "settles_on": latest_sec["settles_on"] if latest_sec else None,
                },
            }
            delivery_records.append(rec)
            grouped.setdefault((aid, sid), []).append(rec)

        # Build candidate summaries per (ad_id, scope_id) — pooling multiple deliveries only when clearly noted, else keeping per-delivery info
        candidates: list[dict[str, Any]] = []
        for (aid, sid), recs in grouped.items():
            if len(recs) == 1:
                c = dict(recs[0])
                c["delivery_ids"] = [c["delivery_id"]]
            else:
                # Provide pooled view while retaining individual delivery_records
                first = recs[0]
                tot_spend = sum(float(r["spend_usd"]) for r in recs)
                all_p_ok = all(r["primary"]["status"] == "confirmed" and r["qualifying_outcomes"] is not None for r in recs)
                tot_out = sum(r["qualifying_outcomes"] for r in recs) if all_p_ok else None
                p_st = "confirmed" if all_p_ok else (recs[-1]["primary"]["status"])
                all_s_ok = all(r["secondary"]["status"] == "confirmed" for r in recs)
                if all_s_ok:
                    s_num = sum(r["secondary"]["numerator"] for r in recs)
                    s_den = sum(r["secondary"]["denominator"] for r in recs)
                    s_val = round(s_num / s_den * 100.0, 2) if s_den else None
                    s_st = "confirmed" if s_den else "unavailable"
                    meets = ((s_val <= sec_limit) if sec_op == "<=" else (s_val >= sec_limit)) if s_val is not None else None
                else:
                    s_num = recs[-1]["secondary"]["numerator"]
                    s_den = recs[-1]["secondary"]["denominator"]
                    s_val = None
                    s_st = recs[-1]["secondary"]["status"]
                    meets = None
                c = dict(first)
                c["delivery_ids"] = [r["delivery_id"] for r in recs]
                c["sub_deliveries"] = [
                    {
                        "delivery_id": r["delivery_id"],
                        "spend_usd": r["spend_usd"],
                        "qualifying_outcomes": r["qualifying_outcomes"],
                        "primary": r["primary"],
                        "secondary": r["secondary"],
                    }
                    for r in recs
                ]
                c["spend_usd"] = _clean_num(tot_spend)
                c["qualifying_outcomes"] = tot_out
                c["primary"] = self._compute_primary_metric(
                    objective, p_st, tot_spend, tot_out, q_contrib_terms.get(aid, outcome_val), incentive_cost, first["ad_limit"]
                )
                c["secondary"] = {
                    "name": sec_metric,
                    "value": s_val,
                    "unit": "percent",
                    "status": s_st,
                    "operator": sec_op,
                    "limit": _clean_num(sec_limit),
                    "meets_limit": meets,
                    "numerator": s_num,
                    "denominator": s_den,
                    "max_tolerated_numerator": math.floor(s_den * sec_limit / 100.0) if (s_den and sec_op == "<=") else None,
                    "settles_on": recs[-1]["secondary"].get("settles_on"),
                }
            lim_c = c.get("ad_limit")
            sp_c = float(c["spend_usd"] or 0.0)
            qo_c = c.get("qualifying_outcomes")
            if objective == "max_confirmed_outcomes" and lim_c and lim_c.get("max_spend_usd") and sp_c > 0 and qo_c:
                if any(w in (lim_c.get("reason") or "").lower() for w in ("no partial", "indivisible", "full")):
                    c["projected_block_outcomes"] = math.floor((float(lim_c["max_spend_usd"]) / sp_c) * qo_c)
            candidates.append(c)

        return {
            "case_id": case_id,
            "campaign_id": campaign_id,
            "as_of": as_of,
            "decision_deadline": request.get("decision_deadline"),
            "budget_usd": _clean_num(float(request["budget_usd"])),
            "objective": objective,
            "success_event": success_event,
            "outcome_value_usd": outcome_val,
            "question_contribution_terms": q_contrib_terms,
            "incentive_cost_usd": incentive_cost,
            "secondary_rule": {"metric": sec_metric, "operator": sec_op, "limit_pct": _clean_num(sec_limit)},
            "scopes": scopes,
            "candidates": candidates,
            "delivery_records": delivery_records,
            "visible_ad_limits": all_visible_limits,
            "future_unapproved_limits_count": len(future_limits),
        }

    @staticmethod
    def _extract_question_contributions(question: str, as_of: str) -> dict[str, float]:
        """Extract signed per-ad contribution terms stated in the question when effective <= as_of."""
        eff_m = re.search(r"effective\s+(?:on\s+)?(\d{4}-\d{2}-\d{2})", question, flags=re.IGNORECASE)
        if eff_m and eff_m.group(1) > as_of:
            return {}
        terms: dict[str, float] = {}
        for amt_s, aid in re.findall(r"\$(\d+(?:\.\d+)?)\s+(?:per\s+[^\.]+?\s+)?for\s+(ad_\d+)", question, flags=re.IGNORECASE):
            terms[aid] = float(amt_s)
        for aid, amt_s in re.findall(r"(ad_\d+)\s*(?:is|at|:)?\s*\$(\d+(?:\.\d+)?)", question, flags=re.IGNORECASE):
            terms.setdefault(aid, float(amt_s))
        return terms

    def _compute_primary_metric(
        self,
        objective: str,
        p_status: str,
        spend: float,
        q_outcomes: int | None,
        outcome_val: float | None,
        incentive_cost: float,
        ad_limit: dict[str, Any] | None,
    ) -> dict[str, Any]:
        if p_status != "confirmed" or q_outcomes is None:
            unit = "USD" if objective in ("cost_per_outcome", "net_value") else "outcomes"
            return {"name": objective, "value": None, "unit": unit, "status": p_status}

        if objective == "cost_per_outcome":
            if q_outcomes <= 0:
                return {"name": "cost_per_outcome", "value": None, "unit": "USD", "status": "unavailable"}
            return {"name": "cost_per_outcome", "value": round(spend / q_outcomes, 2), "unit": "USD", "status": "confirmed"}

        if objective == "max_confirmed_outcomes":
            # Also track cost_per_outcome separately in caller; primary is confirmed outcomes
            return {"name": "max_confirmed_outcomes", "value": int(q_outcomes), "unit": "outcomes", "status": "confirmed"}

        if objective == "net_value":
            # Check if signed contribution is in ad_limit reason (e.g. "Contribution is $9.20 per qualifying order")
            contrib_val = outcome_val
            is_reservation = False
            if contrib_val is None and ad_limit and ad_limit.get("reason"):
                m = re.search(r"[Cc]ontribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)", ad_limit["reason"])
                if m:
                    contrib_val = float(m.group(1))
                    is_reservation = True
            if contrib_val is None:
                return {"name": "net_value", "value": None, "unit": "USD", "status": "unavailable"}
            if is_reservation and ad_limit and ad_limit.get("max_spend_usd") is not None and spend > 0:
                block_price = float(ad_limit["max_spend_usd"])
                proj_outcomes = math.floor(block_price * (q_outcomes / spend))
                net_val = round(proj_outcomes * (contrib_val - incentive_cost) - block_price, 2)
                return {
                    "name": "net_value",
                    "value": net_val,
                    "unit": "USD",
                    "status": "projected",
                    "projected_outcomes": proj_outcomes,
                    "signed_contribution_per_order": contrib_val,
                    "net_per_order": round(contrib_val - incentive_cost, 2),
                    "reservation_price_usd": _clean_num(block_price),
                }
            net_val = round(q_outcomes * (contrib_val - incentive_cost) - spend, 2)
            return {
                "name": "net_value",
                "value": net_val,
                "unit": "USD",
                "status": "confirmed",
                "net_value_per_dollar": round(net_val / spend, 2) if spend > 0 else None,
            }

        return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}

    # ------------------------------------------------------------------
    # Tool 3: get_ab_comparisons
    # ------------------------------------------------------------------
    def get_ab_comparisons(self, campaign_id: str, case_id: str, as_of: str, delivery_ids: list[str]) -> list[dict[str, Any]]:
        with (
            self._conn("ab_tests") as c_ab,
            self._conn("delivery_report") as c_del,
            self._conn("ads") as c_ads,
            self._conn("case_scopes") as c_cs,
            self._conn("outcome_reports") as c_out,
            self._conn("secondary_reports") as c_sec,
        ):
            # Find comparison_ids linked to case's deliveries OR same campaign deliveries visible by as_of
            comp_ids: set[str] = set()
            if delivery_ids:
                ph = ",".join("?" * len(delivery_ids))
                for (cid,) in c_ab.execute(
                    f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph}) AND reported_on <= ?",
                    (*delivery_ids, as_of),
                ).fetchall():
                    comp_ids.add(cid)

            # Also check campaign-wide ab_tests if none matched directly (e.g. peer or sibling tests)
            camp_ads = [r[0] for r in c_ads.execute("SELECT ad_id FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()]
            if camp_ads:
                ph_a = ",".join("?" * len(camp_ads))
                camp_dels = [
                    r[0]
                    for r in c_del.execute(
                        f"SELECT delivery_id FROM delivery_report WHERE ad_id IN ({ph_a}) AND delivery_date <= ?",
                        (*camp_ads, as_of),
                    ).fetchall()
                ]
                if camp_dels:
                    ph_cd = ",".join("?" * len(camp_dels))
                    for (cid,) in c_ab.execute(
                        f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({ph_cd}) AND reported_on <= ?",
                        (*camp_dels, as_of),
                    ).fetchall():
                        comp_ids.add(cid)

            results: list[dict[str, Any]] = []
            for comp_id in sorted(comp_ids):
                arm_rows = [
                    dict(r)
                    for r in c_ab.execute(
                        "SELECT * FROM ab_tests WHERE comparison_id = ? AND reported_on <= ? ORDER BY arm_id, delivery_id",
                        (comp_id, as_of),
                    ).fetchall()
                ]
                if not arm_rows:
                    continue
                arms_out: list[dict[str, Any]] = []
                touches_case = any(ar["delivery_id"] in delivery_ids for ar in arm_rows)
                for ar in arm_rows:
                    did = ar["delivery_id"]
                    d = c_del.execute("SELECT * FROM delivery_report WHERE delivery_id = ?", (did,)).fetchone()
                    d_dict = dict(d) if d else {}
                    ad_id = d_dict.get("ad_id")
                    ad = c_ads.execute("SELECT ad_id, ad_copy, cta, media_path, ad_source, brand FROM ads WHERE ad_id = ?", (ad_id,)).fetchone() if ad_id else None
                    scope = c_cs.execute("SELECT scope_id, region, audience, platform, channel, language FROM case_scopes WHERE scope_id = ?", (d_dict.get("scope_id"),)).fetchone() if d_dict.get("scope_id") else None
                    outs = [
                        dict(r)
                        for r in c_out.execute(
                            "SELECT report_id, event, stage, count, reported_on, settles_on FROM outcome_reports WHERE delivery_id = ? AND stage = 'outcome' AND reported_on <= ? ORDER BY reported_on DESC LIMIT 1",
                            (did, as_of),
                        ).fetchall()
                    ]
                    secs = [
                        dict(r)
                        for r in c_sec.execute(
                            "SELECT report_id, metric, numerator, denominator, reported_on, settles_on FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on DESC LIMIT 1",
                            (did, as_of),
                        ).fetchall()
                    ]
                    ad_mp = ad["media_path"] if ad else ""
                    ad_vis_raw = (self._media_catalog.get(ad_mp) or {}).get("summary") if ad_mp else "Text-only ad."
                    ad_vis = re.sub(r"\s+", " ", ad_vis_raw or "").strip()[:500]
                    spend_v = d_dict.get("spend_usd")
                    out_cnt = outs[0]["count"] if outs else None
                    cpo_v = round(float(spend_v) / float(out_cnt), 2) if (spend_v and out_cnt) else None
                    sec_r = secs[0] if secs else None
                    sec_pct = round(sec_r["numerator"] / sec_r["denominator"] * 100.0, 2) if (sec_r and sec_r.get("numerator") is not None and sec_r.get("denominator")) else None
                    arms_out.append(
                        {
                            "arm_id": ar["arm_id"],
                            "delivery_id": did,
                            "ad_id": ad_id,
                            "ad_copy": ad["ad_copy"] if ad else None,
                            "cta": ad["cta"] if ad else None,
                            "visual_analysis": ad_vis,
                            "region": scope["region"] if scope else None,
                            "spend_usd": spend_v,
                            "outcomes": out_cnt,
                            "cost_per_outcome": cpo_v,
                            "secondary_rate_pct": sec_pct,
                            "secondary_counts": f"{sec_r['numerator']}/{sec_r['denominator']}" if sec_r else None,
                            "changed_element": (ar["changed_element"] or "")[:240],
                            "held_fixed": (ar["held_fixed"] or "")[:200],
                            "assignment_method": (ar["assignment_method"] or "")[:240],
                            "reported_on": ar["reported_on"],
                            "outcome_report_id": outs[0]["report_id"] if outs else None,
                            "secondary_report_id": sec_r["report_id"] if sec_r else None,
                        }
                    )
                results.append(
                    {
                        "comparison_id": comp_id,
                        "directly_linked_to_case": touches_case,
                        "arms": arms_out,
                    }
                )
            direct = [r for r in results if r["directly_linked_to_case"]]
            return direct

    # ------------------------------------------------------------------
    # Tool 4: get_video_segments
    # ------------------------------------------------------------------
    def get_video_segments(self, delivery_ids: list[str], as_of: str) -> dict[str, Any]:
        if not delivery_ids:
            return {"segments": [], "opening_segment": None, "peak_cta_segment": None}
        with self._conn("video_segment_metrics") as c_vsm, self._conn("delivery_report") as c_del:
            ph = ",".join("?" * len(delivery_ids))
            rows = [
                dict(r)
                for r in c_vsm.execute(
                    f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({ph}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                    (*delivery_ids, as_of),
                ).fetchall()
            ]
            del_ad = {
                r["delivery_id"]: r["ad_id"]
                for r in c_del.execute(f"SELECT delivery_id, ad_id FROM delivery_report WHERE delivery_id IN ({ph})", delivery_ids).fetchall()
            }
        for r in rows:
            starts = r.get("playbacks_at_start") or 0
            clicks = r.get("cta_clicks") or 0
            r["ad_variant_id"] = del_ad.get(r["delivery_id"])
            r["timestamp_range"] = _fmt_ts_range(int(r["segment_start_ms"]), int(r["segment_end_ms"]))
            r["cta_clicks_per_100_starts"] = round(clicks / starts * 100.0, 2) if starts > 0 else None
        if not rows:
            return {"segments": [], "opening_segment": None, "peak_cta_segment": None}
        compact_segs = [
            {
                "segment_report_id": r["segment_report_id"],
                "ad_variant_id": r["ad_variant_id"],
                "timestamp_range": r["timestamp_range"],
                "playbacks_at_start": r["playbacks_at_start"],
                "cta_clicks": r["cta_clicks"],
                "cta_clicks_per_100_starts": r["cta_clicks_per_100_starts"],
            }
            for r in rows
        ]
        opening = min(compact_segs, key=lambda r: (r["timestamp_range"], -(r["cta_clicks_per_100_starts"] or 0)))
        peak = max(compact_segs, key=lambda r: (r["cta_clicks_per_100_starts"] if r["cta_clicks_per_100_starts"] is not None else -1.0))
        return {"segments": compact_segs, "opening_segment": opening, "peak_cta_segment": peak}

    # ------------------------------------------------------------------
    # Tool 5: get_creative_and_peer_context
    # ------------------------------------------------------------------
    def get_creative_and_peer_context(self, campaign_id: str, case_ad_ids: list[str], as_of: str) -> dict[str, Any]:
        with (
            self._conn("ads") as c_ads,
            self._conn("delivery_report") as c_del,
            self._conn("case_scopes") as c_cs,
            self._conn("outcome_reports") as c_out,
            self._conn("secondary_reports") as c_sec,
        ):
            all_camp_ads = [dict(r) for r in c_ads.execute("SELECT * FROM ads WHERE campaign_id = ?", (campaign_id,)).fetchall()]
            creatives: list[dict[str, Any]] = []
            peer_creatives: list[dict[str, Any]] = []

            for ad in all_camp_ads:
                mp = ad.get("media_path") or ""
                vlm_info = self._media_catalog.get(mp, {})
                vis_sum = vlm_info.get("summary") or ("Text-only ad (no image/video)." if not mp else "Visual summary pending.")
                vis_sum = re.sub(r"\s+", " ", vis_sum).strip()[:360]
                item = {
                    "ad_id": ad["ad_id"],
                    "ad_source": ad["ad_source"],
                    "brand": ad["brand"],
                    "ad_copy": ad["ad_copy"],
                    "cta": ad["cta"],
                    "media_path": mp,
                    "visual_analysis": vis_sum,
                    "video_duration_ms": vlm_info.get("duration_ms"),
                }
                if ad["ad_source"] == "peer":
                    # Include peer deliveries + performance visible by as_of
                    pdels = [
                        dict(r)
                        for r in c_del.execute(
                            "SELECT * FROM delivery_report WHERE ad_id = ? AND delivery_date <= ?",
                            (ad["ad_id"], as_of),
                        ).fetchall()
                    ]
                    peer_d_info = []
                    for pd in pdels:
                        sc = c_cs.execute("SELECT * FROM case_scopes WHERE scope_id = ?", (pd["scope_id"],)).fetchone()
                        outs = [
                            dict(r)
                            for r in c_out.execute(
                                "SELECT report_id, event, stage, count, reported_on, settles_on, measurement_definition FROM outcome_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on DESC",
                                (pd["delivery_id"], as_of),
                            ).fetchall()
                        ]
                        secs = [
                            dict(r)
                            for r in c_sec.execute(
                                "SELECT report_id, metric, numerator, denominator, window_days, reported_on, settles_on FROM secondary_reports WHERE delivery_id = ? AND reported_on <= ? ORDER BY reported_on DESC",
                                (pd["delivery_id"], as_of),
                            ).fetchall()
                        ]
                        peer_d_info.append(
                            {
                                "delivery_id": pd["delivery_id"],
                                "delivery_date": pd["delivery_date"],
                                "spend_usd": pd["spend_usd"],
                                "region": sc["region"] if sc else None,
                                "audience": sc["audience"] if sc else None,
                                "outcomes": [{"report_id": o["report_id"], "event": o["event"], "stage": o["stage"], "count": o["count"]} for o in outs[:2]],
                                "secondary": [{"report_id": s["report_id"], "metric": s["metric"], "numerator": s["numerator"], "denominator": s["denominator"]} for s in secs[:1]],
                            }
                        )
                    item["deliveries"] = peer_d_info
                    peer_creatives.append(item)
                elif ad["ad_id"] in case_ad_ids or not case_ad_ids:
                    creatives.append(item)

        return {"campaign_creatives": creatives, "peer_creatives": peer_creatives}

    # ------------------------------------------------------------------
    # Tool 6: solve_verified_allocations
    # ------------------------------------------------------------------
    def solve_verified_allocations(
        self,
        request: dict[str, Any],
        evidence: dict[str, Any],
        exclusive_block: bool = False,
        per_ad_contribution: dict[str, float] | None = None,
        allow_projected: bool = False,
        max_alloc_override: dict[str, float] | None = None,
        excluded_pairs: list[tuple[str, str]] | None = None,
    ) -> dict[str, Any]:
        """Deterministically solve budget allocation within all eligibility, secondary, ad, and scope limits."""
        budget = float(request["budget_usd"])
        objective = request["objective"]
        incentive = float(request["incentive_cost_usd"]) if request.get("incentive_cost_usd") not in ("", None) else 0.0
        excl = set(tuple(p) for p in (excluded_pairs or []))
        ad_overrides = max_alloc_override or {}

        eligible_pool: list[dict[str, Any]] = []
        notes: list[str] = []

        indivisible_count = sum(
            1
            for c in evidence["candidates"]
            if c["eligible_scope"]
            and c.get("ad_limit")
            and any(w in (c["ad_limit"].get("reason") or "").lower() for w in ("no partial", "indivisible", "full $"))
        )
        if indivisible_count >= 2 or "at most one" in (request.get("question") or "").lower() or "book just one" in (request.get("question") or "").lower():
            exclusive_block = True

        for c in evidence["candidates"]:
            aid = c["ad_variant_id"]
            sid = c["scope_id"]
            if (aid, sid) in excl:
                notes.append(f"Excluded ({aid}, {sid}) per agent decision.")
                continue
            if not c["eligible_scope"]:
                notes.append(f"Ineligible scope {sid} ({c['scope_region']}) for {aid}.")
                continue
            if c["secondary"]["meets_limit"] is not True:
                notes.append(f"({aid}, {sid}) secondary limit not met (status={c['secondary']['status']}, meets={c['secondary']['meets_limit']}).")
                continue

            p = dict(c["primary"])
            p_val = p.get("value")
            p_st = p.get("status")
            if per_ad_contribution and aid in per_ad_contribution and objective == "net_value":
                # Recompute with agent-extracted per-ad signed contribution terms
                spend = float(c["spend_usd"])
                q_out = c["qualifying_outcomes"]
                if q_out is not None and p_st == "confirmed":
                    contrib = float(per_ad_contribution[aid])
                    lim = c.get("ad_limit")
                    is_res = bool(lim and lim.get("max_spend_usd") and ("reservation" in (lim.get("reason") or "").lower() or "booking" in (lim.get("reason") or "").lower()))
                    if is_res and spend > 0:
                        b_price = float(lim["max_spend_usd"])
                        proj_out = math.floor(b_price * (q_out / spend))
                        p_val = round(proj_out * (contrib - incentive) - b_price, 2)
                        p_st = "projected"
                    else:
                        p_val = round(q_out * (contrib - incentive) - spend, 2)
                    p["value"] = p_val
                    p["status"] = p_st

            allowed_statuses = {"confirmed", "projected"} if (allow_projected or p_st == "projected") else {"confirmed"}
            if p_st not in allowed_statuses or p_val is None:
                notes.append(f"({aid}, {sid}) primary unavailable/unconfirmed (status={p_st}).")
                continue

            if objective == "net_value" and p_val <= 0:
                notes.append(f"({aid}, {sid}) non-positive net_value={p_val}.")
                continue

            lim = c.get("ad_limit")
            ad_cap = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else None
            if aid in ad_overrides:
                ad_cap = min(ad_cap, float(ad_overrides[aid])) if ad_cap is not None else float(ad_overrides[aid])
            scope_cap = float(c["scope_max_spend_usd"]) if c["scope_max_spend_usd"] is not None else None

            if ad_cap is not None and ad_cap <= 0:
                notes.append(f"({aid}, {sid}) blocked by ad_limit=$0 ({lim.get('reason', '')}).")
                continue
            if scope_cap is not None and scope_cap <= 0:
                notes.append(f"({aid}, {sid}) blocked by scope_cap=$0.")
                continue

            # Ranking score (higher is better)
            spend = float(c["spend_usd"])
            q_out = c["qualifying_outcomes"] or 0
            if objective == "cost_per_outcome":
                score = (-float(p_val), q_out)
            elif objective == "max_confirmed_outcomes":
                # If exclusive indivisible block quote, compute projected outcomes at block price
                if exclusive_block and ad_cap is not None and spend > 0:
                    proj = math.floor((ad_cap / spend) * q_out)
                    score = (proj, -ad_cap)
                else:
                    eff = (q_out / spend) if spend > 0 else 0.0
                    score = (eff, q_out)
            elif objective == "net_value":
                if exclusive_block:
                    score = (float(p_val), (float(p_val) / spend) if spend > 0 else 0.0)
                else:
                    nv_per_dollar = float(p_val) / spend if spend > 0 else 0.0
                    score = (nv_per_dollar, float(p_val))
            else:
                score = (0.0, 0.0)

            eligible_pool.append(
                {
                    "ad_variant_id": aid,
                    "scope_id": sid,
                    "ad_cap": ad_cap,
                    "scope_cap": scope_cap,
                    "score": score,
                    "indivisible": bool(lim and any(w in (lim.get("reason") or "").lower() for w in ("no partial", "indivisible", "full $"))),
                }
            )

        eligible_pool.sort(key=lambda x: x["score"], reverse=True)

        allocations: list[dict[str, Any]] = []
        rem_budget = budget
        rem_scope: dict[str, float] = {}
        for item in eligible_pool:
            if item["scope_id"] not in rem_scope and item["scope_cap"] is not None:
                rem_scope[item["scope_id"]] = item["scope_cap"]

        for item in eligible_pool:
            if rem_budget <= 1e-6:
                break
            sid = item["scope_id"]
            avail = rem_budget
            if sid in rem_scope:
                avail = min(avail, rem_scope[sid])
            if item["ad_cap"] is not None:
                avail = min(avail, item["ad_cap"])
            if avail <= 1e-6:
                continue
            if item["indivisible"] and item["ad_cap"] is not None and avail + 1e-6 < item["ad_cap"]:
                notes.append(f"Skipped indivisible block ({item['ad_variant_id']}, {sid}) needing ${item['ad_cap']}, only ${avail} available.")
                continue
            amt = _clean_num(avail)
            allocations.append(
                {
                    "ad_variant_id": item["ad_variant_id"],
                    "scope": {"scope_id": sid},
                    "allocation_usd": amt,
                }
            )
            rem_budget = round(rem_budget - float(amt), 2)
            if sid in rem_scope:
                rem_scope[sid] = round(rem_scope[sid] - float(amt), 2)
            if exclusive_block:
                break

        unalloc = _clean_num(max(0.0, round(rem_budget, 2)))
        return {
            "allocations": allocations,
            "unallocated_budget_usd": unalloc,
            "notes": notes,
        }
