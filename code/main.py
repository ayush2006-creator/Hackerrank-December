#!/usr/bin/env python3
"""Evidence-first marketing allocation agent.

The deterministic layer retrieves cutoff-eligible evidence from all supplied
SQLite stores (deliveries, scopes, outcomes, secondary metrics, ad limits,
creatives, A/B tests, and video segment metrics), selects permissible
allocations, analyzes completed A/B comparisons, and synthesizes creative and
proposed-test recommendations.  Bedrock is optional and enriches prose and
creative/test framing while staying bounded by verified IDs and numbers.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sqlite3
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from augmentation.llm_augment_samples import load_local_env


OUTPUT_FIELDS = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)


def json_cell(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def load_requests(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_number(value: str) -> float | None:
    return float(value) if value else None


def secondary_passes(value: float | None, operator: str, limit: float) -> bool | None:
    if value is None:
        return None
    if operator == "<=":
        return value <= limit
    if operator == ">=":
        return value >= limit
    raise ValueError(f"Unsupported secondary operator: {operator}")


def attach(connection: sqlite3.Connection, alias: str, path: Path) -> None:
    connection.execute(f"ATTACH DATABASE ? AS {alias}", (str(path),))


def enrich_delivery_row(row: sqlite3.Row, request: dict[str, str]) -> dict[str, Any]:
    outcome_count = row["outcome_count"]
    primary_status = "confirmed" if outcome_count is not None else "pending"
    cpo = round(row["spend_usd"] / outcome_count, 2) if outcome_count else None
    denominator = row["denominator"]
    secondary_value = (
        round(row["numerator"] * 100 / denominator, 2)
        if row["numerator"] is not None and denominator
        else None
    )
    secondary_status = (
        "confirmed"
        if row["numerator"] is not None and denominator
        else "pending"
        if row["numerator"] is None
        else "unavailable"
    )
    return {
        **dict(row),
        "outcome_count": outcome_count,
        "primary_status": primary_status,
        "cpo": cpo,
        "secondary_value": secondary_value,
        "secondary_status": secondary_status,
        "secondary_meets_limit": secondary_passes(
            secondary_value,
            request["secondary_operator"],
            float(request["secondary_limit_pct"]),
        ),
    }


def _query_case_deliveries(
    request: dict[str, str],
    dataset: Path,
    eligible_flag: int,
) -> list[dict[str, Any]]:
    """Return latest, cutoff-eligible delivery facts for scopes matching eligible_flag."""
    connection = sqlite3.connect(dataset / "delivery_report.sqlite")
    connection.row_factory = sqlite3.Row
    attach(connection, "scopesdb", dataset / "case_scopes.sqlite")
    attach(connection, "outcomesdb", dataset / "outcome_reports.sqlite")
    attach(connection, "secondarydb", dataset / "secondary_reports.sqlite")
    attach(connection, "limitsdb", dataset / "ad_limits.sqlite")

    sql = """
    WITH latest_outcome AS (
        SELECT report_id, delivery_id, count, reported_on, settles_on,
               ROW_NUMBER() OVER (PARTITION BY delivery_id ORDER BY reported_on DESC, report_id DESC) AS rn
        FROM outcomesdb.outcome_reports
        WHERE event = ? AND stage = 'outcome' AND reported_on <= ?
    ), latest_secondary AS (
        SELECT report_id, delivery_id, numerator, denominator, window_days, reported_on, settles_on,
               ROW_NUMBER() OVER (PARTITION BY delivery_id ORDER BY reported_on DESC, report_id DESC) AS rn
        FROM secondarydb.secondary_reports
        WHERE metric = ? AND reported_on <= ?
    ), latest_limit AS (
        SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, reason,
               ROW_NUMBER() OVER (PARTITION BY scope_id, ad_id ORDER BY effective_on DESC, reported_on DESC, limit_id DESC) AS rn
        FROM limitsdb.ad_limits
        WHERE effective_on <= ? AND reported_on <= ?
    )
    SELECT d.delivery_id, d.scope_id, d.delivery_date, d.impressions, d.clicks, d.spend_usd, d.ad_id,
           s.country, s.region, s.audience, s.platform, s.channel, s.eligible, s.max_spend_usd AS scope_cap,
           o.report_id AS outcome_report_id, o.count AS outcome_count, o.settles_on AS outcome_settles_on,
           q.report_id AS secondary_report_id, q.numerator, q.denominator, q.window_days,
           q.settles_on AS secondary_settles_on,
           l.limit_id, l.max_spend_usd AS ad_cap, l.remaining_capacity, l.reason AS limit_reason
    FROM delivery_report d
    JOIN scopesdb.case_scopes s ON s.scope_id = d.scope_id
    LEFT JOIN latest_outcome o ON o.delivery_id = d.delivery_id AND o.rn = 1
    LEFT JOIN latest_secondary q ON q.delivery_id = d.delivery_id AND q.rn = 1
    LEFT JOIN latest_limit l ON l.scope_id = d.scope_id AND l.ad_id = d.ad_id AND l.rn = 1
    WHERE s.case_id = ? AND s.eligible = ? AND d.delivery_date <= ?
    ORDER BY d.scope_id, d.ad_id, d.delivery_id
    """
    cutoff = request["as_of"]
    rows = connection.execute(
        sql,
        (
            request["success_event"],
            cutoff,
            request["secondary_metric"],
            cutoff,
            cutoff,
            cutoff,
            request["case_id"],
            eligible_flag,
            cutoff,
        ),
    ).fetchall()
    connection.close()
    return [enrich_delivery_row(row, request) for row in rows]


def retrieve_candidates(request: dict[str, str], dataset: Path) -> list[dict[str, Any]]:
    """Return latest, cutoff-eligible delivery facts for every eligible scope."""
    return _query_case_deliveries(request, dataset, eligible_flag=1)


def retrieve_ineligible_deliveries(request: dict[str, str], dataset: Path) -> list[dict[str, Any]]:
    """Return cutoff-eligible delivery facts for ineligible case scopes (context/evidence only)."""
    return _query_case_deliveries(request, dataset, eligible_flag=0)


def retrieve_ads(request: dict[str, str], dataset: Path, referenced_ad_ids: set[str]) -> dict[str, dict[str, Any]]:
    """Return campaign and peer creatives from ads.sqlite."""
    connection = sqlite3.connect(dataset / "ads.sqlite")
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        "SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads WHERE campaign_id = ?",
        (request["campaign_id"],),
    ).fetchall()
    ads = {row["ad_id"]: dict(row) for row in rows}
    missing_ids = sorted(referenced_ad_ids - set(ads))
    if missing_ids:
        placeholders = ",".join("?" for _ in missing_ids)
        extra_rows = connection.execute(
            f"SELECT ad_id, campaign_id, ad_copy, cta, media_path, ad_source, brand FROM ads WHERE ad_id IN ({placeholders})",
            missing_ids,
        ).fetchall()
        for row in extra_rows:
            ads[row["ad_id"]] = dict(row)
    connection.close()
    return ads


def retrieve_peer_deliveries(request: dict[str, str], dataset: Path) -> list[dict[str, Any]]:
    """Return peer ad deliveries for the campaign available by as_of."""
    connection = sqlite3.connect(dataset / "delivery_report.sqlite")
    connection.row_factory = sqlite3.Row
    attach(connection, "scopesdb", dataset / "case_scopes.sqlite")
    attach(connection, "adsdb", dataset / "ads.sqlite")
    attach(connection, "outcomesdb", dataset / "outcome_reports.sqlite")
    attach(connection, "secondarydb", dataset / "secondary_reports.sqlite")

    sql = """
    WITH latest_outcome AS (
        SELECT report_id, delivery_id, count, reported_on, settles_on,
               ROW_NUMBER() OVER (PARTITION BY delivery_id ORDER BY reported_on DESC, report_id DESC) AS rn
        FROM outcomesdb.outcome_reports
        WHERE stage = 'outcome' AND reported_on <= ?
    ), latest_secondary AS (
        SELECT report_id, delivery_id, numerator, denominator, window_days, reported_on, settles_on,
               ROW_NUMBER() OVER (PARTITION BY delivery_id ORDER BY reported_on DESC, report_id DESC) AS rn
        FROM secondarydb.secondary_reports
        WHERE reported_on <= ?
    )
    SELECT d.delivery_id, d.scope_id, d.delivery_date, d.impressions, d.clicks, d.spend_usd, d.ad_id,
           a.brand, a.ad_copy, a.cta, a.media_path, a.ad_source,
           s.country, s.region, s.audience, s.platform, s.channel,
           o.report_id AS outcome_report_id, o.count AS outcome_count, o.settles_on AS outcome_settles_on,
           q.report_id AS secondary_report_id, q.numerator, q.denominator, q.window_days,
           q.settles_on AS secondary_settles_on
    FROM delivery_report d
    JOIN adsdb.ads a ON a.ad_id = d.ad_id
    JOIN scopesdb.case_scopes s ON s.scope_id = d.scope_id
    LEFT JOIN latest_outcome o ON o.delivery_id = d.delivery_id AND o.rn = 1
    LEFT JOIN latest_secondary q ON q.delivery_id = d.delivery_id AND q.rn = 1
    WHERE a.campaign_id = ? AND a.ad_source = 'peer' AND s.case_id IS NULL AND d.delivery_date <= ?
    ORDER BY d.delivery_id
    """
    cutoff = request["as_of"]
    rows = connection.execute(sql, (cutoff, cutoff, request["campaign_id"], cutoff)).fetchall()
    connection.close()
    return [enrich_delivery_row(row, request) for row in rows]


def retrieve_ab_tests(request: dict[str, str], dataset: Path) -> list[dict[str, Any]]:
    """Return completed A/B test rows and joined arm metrics available by as_of."""
    connection = sqlite3.connect(dataset / "ab_tests.sqlite")
    connection.row_factory = sqlite3.Row
    attach(connection, "deliverydb", dataset / "delivery_report.sqlite")
    attach(connection, "scopesdb", dataset / "case_scopes.sqlite")
    attach(connection, "outcomesdb", dataset / "outcome_reports.sqlite")
    attach(connection, "secondarydb", dataset / "secondary_reports.sqlite")

    sql = """
    WITH latest_outcome AS (
        SELECT report_id, delivery_id, count, reported_on,
               ROW_NUMBER() OVER (PARTITION BY delivery_id ORDER BY reported_on DESC, report_id DESC) AS rn
        FROM outcomesdb.outcome_reports
        WHERE event = ? AND stage = 'outcome' AND reported_on <= ?
    ), latest_secondary AS (
        SELECT report_id, delivery_id, numerator, denominator, window_days, reported_on,
               ROW_NUMBER() OVER (PARTITION BY delivery_id ORDER BY reported_on DESC, report_id DESC) AS rn
        FROM secondarydb.secondary_reports
        WHERE metric = ? AND reported_on <= ?
    )
    SELECT ab.comparison_id, ab.arm_id, ab.delivery_id, ab.assignment_method,
           ab.changed_element, ab.held_fixed, ab.reported_on,
           d.ad_id, d.scope_id, d.delivery_date, d.spend_usd,
           s.region, s.country, s.audience, s.platform, s.channel,
           o.report_id AS outcome_report_id, o.count AS outcome_count,
           q.report_id AS secondary_report_id, q.numerator, q.denominator
    FROM ab_tests ab
    JOIN deliverydb.delivery_report d ON d.delivery_id = ab.delivery_id
    JOIN scopesdb.case_scopes s ON s.scope_id = d.scope_id
    LEFT JOIN latest_outcome o ON o.delivery_id = d.delivery_id AND o.rn = 1
    LEFT JOIN latest_secondary q ON q.delivery_id = d.delivery_id AND q.rn = 1
    WHERE s.case_id = ? AND ab.reported_on <= ? AND d.delivery_date <= ?
    ORDER BY ab.comparison_id, ab.arm_id, ab.delivery_id
    """
    cutoff = request["as_of"]
    rows = connection.execute(
        sql,
        (
            request["success_event"],
            cutoff,
            request["secondary_metric"],
            cutoff,
            request["case_id"],
            cutoff,
            cutoff,
        ),
    ).fetchall()
    connection.close()
    return [dict(row) for row in rows]


def retrieve_video_segments(request: dict[str, str], dataset: Path) -> list[dict[str, Any]]:
    """Return video segment metrics for the case's deliveries available by as_of."""
    connection = sqlite3.connect(dataset / "video_segment_metrics.sqlite")
    connection.row_factory = sqlite3.Row
    attach(connection, "deliverydb", dataset / "delivery_report.sqlite")
    attach(connection, "scopesdb", dataset / "case_scopes.sqlite")

    sql = """
    SELECT v.segment_report_id, v.delivery_id, v.segment_start_ms, v.segment_end_ms,
           v.playbacks_at_start, v.playbacks_at_end, v.cta_clicks, v.reported_on,
           d.ad_id, d.scope_id, s.region, s.country
    FROM video_segment_metrics v
    JOIN deliverydb.delivery_report d ON d.delivery_id = v.delivery_id
    JOIN scopesdb.case_scopes s ON s.scope_id = d.scope_id
    WHERE s.case_id = ? AND v.reported_on <= ? AND d.delivery_date <= ?
    ORDER BY v.delivery_id, v.segment_start_ms
    """
    cutoff = request["as_of"]
    rows = connection.execute(sql, (request["case_id"], cutoff, cutoff)).fetchall()
    connection.close()
    segments: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        starts = item["playbacks_at_start"]
        clicks = item["cta_clicks"]
        item["cta_per_100_playbacks"] = (
            round(clicks * 100 / starts, 2) if starts and clicks is not None else None
        )
        item["timestamp_range"] = format_ms_range(item["segment_start_ms"], item["segment_end_ms"])
        segments.append(item)
    return segments


def format_ms(ms: int) -> str:
    seconds = ms / 1000.0
    mins = int(seconds // 60)
    rem = seconds - mins * 60
    if rem.is_integer():
        return f"{mins:02d}:{int(rem):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def format_ms_range(start_ms: int, end_ms: int) -> str:
    return f"{format_ms(start_ms)}–{format_ms(end_ms)}"


def primary_metric(request: dict[str, str], candidate: dict[str, Any]) -> dict[str, Any]:
    objective = request["objective"]
    if objective == "cost_per_outcome":
        return {
            "name": objective,
            "value": candidate["cpo"],
            "unit": "USD",
            "status": candidate["primary_status"] if candidate["cpo"] is not None else "unavailable",
        }
    if objective == "max_confirmed_outcomes":
        return {
            "name": objective,
            "value": candidate["outcome_count"],
            "unit": "count",
            "status": candidate["primary_status"],
        }
    if objective == "net_value":
        value = parse_number(request["outcome_value_usd"])
        incentive = parse_number(request["incentive_cost_usd"])
        if value is not None and candidate["outcome_count"] is not None:
            net = candidate["outcome_count"] * (value - (incentive or 0)) - candidate["spend_usd"]
            return {"name": objective, "value": round(net, 2), "unit": "USD", "status": "confirmed"}
        return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
    raise ValueError(f"Unsupported objective: {objective}")


def candidate_is_fundable(request: dict[str, str], candidate: dict[str, Any]) -> bool:
    primary = primary_metric(request, candidate)
    return primary["status"] == "confirmed" and candidate["secondary_meets_limit"] is True


def candidate_sort_key(request: dict[str, str], candidate: dict[str, Any]) -> tuple[float, float, str, str]:
    primary = primary_metric(request, candidate)
    objective = request["objective"]
    if objective == "cost_per_outcome":
        value = primary["value"] if primary["value"] is not None else math.inf
        return (value, 0, candidate["scope_id"], candidate["ad_id"])
    if objective == "max_confirmed_outcomes":
        value = primary["value"] if primary["value"] is not None else -math.inf
        return (-value, 0, candidate["scope_id"], candidate["ad_id"])
    if objective == "net_value":
        value = primary["value"] / candidate["spend_usd"] if primary["value"] is not None and candidate["spend_usd"] else -math.inf
        return (-value, 0, candidate["scope_id"], candidate["ad_id"])
    raise ValueError(f"Unsupported objective: {objective}")


def allocate(request: dict[str, str], candidates: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
    remaining_budget = float(request["budget_usd"])
    used_by_scope: dict[str, float] = {}
    used_by_ad_scope: dict[tuple[str, str], float] = {}
    allocations: list[dict[str, Any]] = []
    for candidate in sorted((c for c in candidates if candidate_is_fundable(request, c)), key=lambda c: candidate_sort_key(request, c)):
        scope_id, ad_id = candidate["scope_id"], candidate["ad_id"]
        scope_remaining = max(0.0, float(candidate["scope_cap"] or 0) - used_by_scope.get(scope_id, 0.0))
        ad_remaining = math.inf
        if candidate["ad_cap"] is not None:
            ad_remaining = max(0.0, float(candidate["ad_cap"]) - used_by_ad_scope.get((scope_id, ad_id), 0.0))
        amount = min(remaining_budget, scope_remaining, ad_remaining)
        if amount <= 0:
            continue
        amount = round(amount, 2)
        allocations.append(
            {
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "allocation_usd": int(amount) if amount.is_integer() else amount,
            }
        )
        used_by_scope[scope_id] = used_by_scope.get(scope_id, 0.0) + amount
        used_by_ad_scope[(scope_id, ad_id)] = used_by_ad_scope.get((scope_id, ad_id), 0.0) + amount
        remaining_budget = round(remaining_budget - amount, 2)
        if remaining_budget <= 0:
            break
    return allocations, remaining_budget


def metrics_json(request: dict[str, str], candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
    metrics: list[dict[str, Any]] = []
    for candidate in candidates:
        metrics.append(
            {
                "ad_variant_id": candidate["ad_id"],
                "scope": {"scope_id": candidate["scope_id"]},
                "spend_usd": candidate["spend_usd"],
                "qualifying_outcomes": candidate["outcome_count"],
                "primary": primary_metric(request, candidate),
                "secondary": {
                    "name": request["secondary_metric"],
                    "value": candidate["secondary_value"],
                    "unit": "percent",
                    "status": candidate["secondary_status"],
                    "limit": float(request["secondary_limit_pct"]),
                    "operator": request["secondary_operator"],
                    "meets_limit": candidate["secondary_meets_limit"],
                },
            }
        )
    return metrics


def _parse_changed_clauses(changed_element: str) -> list[str]:
    sentences = [s.strip().rstrip(".") for s in re.split(r"(?<=[.!?])\s+", changed_element.strip()) if s.strip()]
    tail = [s for s in sentences if any(k in s.lower() for k in ("changed", "added", "removed", "replaced", "switched", "moved", "different"))]
    text = tail[-1] if tail else sentences[-1]
    text = re.sub(r"^(?:the\s+)?(?:attachment|product image|copy|ad copy|headline|cta|opening)\s+changed\s+(?:from|in)\s+(?:both\s+)?", "", text, flags=re.I)
    parts = [p.strip() for p in re.split(r"\s+\band\b\s+|,\s*", text) if p.strip()]
    return parts or [text]


def _parse_held_fixed_clauses(held_fixed: str) -> list[str]:
    first_sentence = re.split(r"(?<=[.!?])\s+", held_fixed.strip())[0].rstrip(".")
    body = re.sub(r"^both arms shared\s+", "", first_sentence, flags=re.I)
    raw_items = [item.strip() for item in re.split(r",\s*(?:and\s+)?|\s+and\s+", body) if item.strip()]
    cleaned = [re.sub(r"^and\s+", "", item, flags=re.I).strip() for item in raw_items if item.strip()]
    return cleaned or [first_sentence]


def build_analyzed_comparisons(request: dict[str, str], ab_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate completed A/B test rows into structured analyzed comparisons."""
    if not ab_rows:
        return []
    by_comp: dict[str, list[dict[str, Any]]] = {}
    for row in ab_rows:
        by_comp.setdefault(row["comparison_id"], []).append(row)

    results: list[dict[str, Any]] = []
    limit_pct = float(request["secondary_limit_pct"])
    operator = request["secondary_operator"]
    for comp_id in sorted(by_comp):
        comp_rows = by_comp[comp_id]
        by_arm: dict[str, list[dict[str, Any]]] = {}
        for row in comp_rows:
            by_arm.setdefault(row["arm_id"], []).append(row)

        arms = sorted(by_arm)
        arm_summaries: list[str] = []
        varied: list[str] = []
        held_fixed: list[str] = []
        for arm_id in arms:
            rows = by_arm[arm_id]
            spend = round(sum(float(r["spend_usd"]) for r in rows), 2)
            outcomes_known = all(r["outcome_count"] is not None for r in rows)
            outcomes = sum(int(r["outcome_count"]) for r in rows) if outcomes_known else None
            sec_known = all(r["numerator"] is not None and r["denominator"] for r in rows)
            num = sum(int(r["numerator"]) for r in rows) if sec_known else None
            den = sum(int(r["denominator"]) for r in rows) if sec_known else None
            sec_pct = round(num * 100 / den, 2) if (num is not None and den) else None
            passes = secondary_passes(sec_pct, operator, limit_pct)
            cpo = round(spend / outcomes, 2) if outcomes else None
            status_word = "passed" if passes is True else "failed" if passes is False else "pending"
            cpo_text = f"${cpo} per outcome" if cpo is not None else "pending primary"
            sec_text = f"{sec_pct}% ({num}/{den}, {status_word} {operator} {limit_pct}%)" if sec_pct is not None else "secondary pending"
            arm_summaries.append(f"{arm_id} (${spend} spend, {outcomes} outcomes, {cpo_text}, {sec_text})")
            if not varied:
                varied = _parse_changed_clauses(rows[0]["changed_element"])
            if not held_fixed:
                held_fixed = _parse_held_fixed_clauses(rows[0]["held_fixed"])

        results.append(
            {
                "status": "analyzed",
                "comparison_id": comp_id,
                "arms": arms,
                "varied": varied,
                "held_fixed": held_fixed,
                "finding": "; ".join(arm_summaries) + ".",
            }
        )
    return results


def normalize_question_text(question: str) -> str:
    return re.sub(r"[\u2010-\u2015\u2212]", "-", question).lower()


def wants_proposed_test(question: str) -> bool:
    ql = normalize_question_text(question)
    patterns = (
        r"\b(propose|design|draft|sketch|specify|recommend|outline|suggest|prepare|create|wants)\b[^.?!]{0,100}\b(a/b test|experiment|comparison|follow-up|(?<!stress-)test(?!\s+drive))\b",
        r"\b(testable sentence|testable statement|opening-shot test|verification-message test|delivery-message test|opening test|a/b test)\b",
        r"\bhow you would evaluate the result\b",
        r"\b(justify switching|permit a copy change|isolate the framing)\b",
        r"\bwhether the balance can buy\b",
    )
    return any(re.search(p, ql) for p in patterns)


def wants_creative_rec(question: str) -> bool:
    ql = normalize_question_text(question)
    patterns = (
        r"\b(recommend|propose|write|draft|make|replace|edit|suggest|craft|create|prepare|outline)\b[^.?!]{0,100}\b(opening|shot|copy|sentence|statement|headline|cta|creative|still|framing|message|edit|controlled test|follow-up)\b",
        r"\b(testable sentence|testable statement|opening-shot test|verification-message test|delivery-message test|opening edit|copy experiment)\b",
        r"\bspecify a follow-up that can isolate\b",
        r"\bnew creative\b",
    )
    return any(re.search(p, ql) for p in patterns)


def parse_test_feasibility(
    question: str,
    request: dict[str, str],
    leftover: float,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """Extract deterministic test-budget and optional deadline feasibility fields."""
    ql = normalize_question_text(question)
    per_arm_match = re.search(
        r"\$(\d+(?:\.\d+)?)\s*(?:-?\s*per[-\s]*arm|of media\s+(?:per|for each)\s+arm)",
        ql,
    ) or re.search(r"\b(?:per|for each)\s+arm[^.?!]{0,80}\$(\d+(?:\.\d+)?)", ql)
    if not per_arm_match:
        return {}

    per_arm = float(per_arm_match.group(1))
    fee_match = re.search(
        r"(?:plus\s+(?:a\s+)?(?:one-time\s+)?|setup\s+fee\s+of\s+)\$(\d+(?:\.\d+)?)\s*(?:setup\s+fee|fee)?",
        ql,
    )
    setup_fee = float(fee_match.group(1)) if fee_match else 0.0
    estimated_cost = round(2 * per_arm + setup_fee, 2)
    available = round(leftover, 2)
    result: dict[str, Any] = {
        "estimated_cost_usd": int(estimated_cost) if estimated_cost.is_integer() else estimated_cost,
        "available_for_test_usd": int(available) if available.is_integer() else available,
        "fits_budget": available >= estimated_cost,
    }

    # Include fits_deadline only when the request names a specific test/review date.
    date_match = re.search(r"(?:by|before)\s+(\d{4}-\d{2}-\d{2})", ql)
    if date_match:
        target_date = date.fromisoformat(date_match.group(1))
        windows = [int(c["window_days"]) for c in candidates if c.get("window_days")]
        settle_days = (max(windows) if windows else 7) + 1
        earliest_settle = date.fromisoformat(request["as_of"]) + timedelta(days=settle_days)
        result["fits_deadline"] = earliest_settle <= target_date
    return result


def select_target_ad(
    request: dict[str, str],
    candidates: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    ads: dict[str, dict[str, Any]],
) -> str | None:
    if allocations:
        funded_ids = [str(row["ad_variant_id"]) for row in allocations]
        if len(set(funded_ids)) > 1:
            ql = normalize_question_text(request["question"])
            if "starter" in ql or "tests" in ql:
                for ad_id in funded_ids:
                    copy_text = (ads.get(ad_id, {}).get("ad_copy") or "").lower()
                    if "starter" not in copy_text and "tests" not in copy_text:
                        return ad_id
        return funded_ids[0]
    fundable = sorted((c for c in candidates if candidate_is_fundable(request, c)), key=lambda c: candidate_sort_key(request, c))
    if fundable:
        return str(fundable[0]["ad_id"])
    if candidates:
        return str(candidates[0]["ad_id"])
    campaign_ads = sorted(ad_id for ad_id, ad in ads.items() if ad.get("ad_source") == "campaign")
    return campaign_ads[0] if campaign_ads else None


def build_creative_and_proposed_test(
    request: dict[str, str],
    candidates: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    ads: dict[str, dict[str, Any]],
    peer_deliveries: list[dict[str, Any]],
    ab_rows: list[dict[str, Any]],
    video_segments: list[dict[str, Any]],
    leftover: float,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically generate creative_recommendations_json and proposed comparisons."""
    question = request["question"]
    need_creative = wants_creative_rec(question)
    need_test = wants_proposed_test(question)
    if not need_creative and not need_test:
        return [], []

    target_ad_id = select_target_ad(request, candidates, allocations, ads)
    target_ad = ads.get(target_ad_id or "", {})
    primary_name = request["objective"].replace("_", " ")
    sec_name = request["secondary_metric"].replace("_", " ")
    sec_rule = f"{sec_name} stays {request['secondary_operator']} {request['secondary_limit_pct']}%"
    decision_rule = f"Switch if the test variant improves {primary_name} and {sec_rule} once both arms settle."

    creative_recs: list[dict[str, Any]] = []
    proposed_comps: list[dict[str, Any]] = []

    # Case 1: Video segment evidence available and question asks about opening/shot/timestamp/video
    ql = normalize_question_text(question)
    if video_segments and any(k in ql for k in ("opening", "timestamp", "shot", "selector", "video")):
        non_zero = [s for s in video_segments if s["segment_start_ms"] > 0 and s["cta_per_100_playbacks"] is not None]
        best_seg = max(
            non_zero or video_segments,
            key=lambda s: (s["cta_per_100_playbacks"] or -1.0, s["cta_clicks"] or -1),
        )
        seg_ad_id = best_seg["ad_id"]
        ts = best_seg["timestamp_range"]
        if need_creative:
            creative_recs.append(
                {
                    "ad_variant_id": seg_ad_id,
                    "element": "video opening",
                    "reference": ts,
                    "proposed_change": f"Open with the {ts} segment from {seg_ad_id} ({best_seg['cta_clicks']} CTA clicks across {best_seg['playbacks_at_start']} starts).",
                    "reason": f"Segment {ts} achieved {best_seg['cta_per_100_playbacks']} CTA clicks per 100 playbacks.",
                    "source_id": best_seg["segment_report_id"],
                }
            )
        if need_test:
            comp: dict[str, Any] = {
                "status": "proposed",
                "comparison_id": None,
                "arms": [f"Current {seg_ad_id} opening", f"{seg_ad_id} opening with {ts} segment"],
                "varied": ["opening scene"],
                "held_fixed": ["audience", "copy", "CTA", "offer", "placement"],
                "decision_rule": decision_rule,
            }
            comp.update(parse_test_feasibility(question, request, leftover, candidates))
            proposed_comps.append(comp)
        return creative_recs, proposed_comps

    # Case 2: Peer ad comparison / borrowing angle
    peer_ads = [ad for ad in ads.values() if ad.get("ad_source") == "peer"]
    if peer_ads and any(k in ql for k in ("peer", "borrow", "angle") + tuple(a["brand"].lower() for a in peer_ads)):
        peer = peer_ads[0]
        if need_creative:
            creative_recs.append(
                {
                    "ad_variant_id": target_ad_id,
                    "element": "delivery copy",
                    "reference": peer["ad_copy"] or "",
                    "proposed_change": f"Test a single client-approved offer angle inspired by {peer['brand']} ({peer['ad_id']}) on {target_ad_id}.",
                    "reason": f"Isolate one deliverable promise from {peer['ad_id']} instead of bundling multiple peer incentives.",
                    "source_id": peer["ad_id"],
                }
            )
        if need_test:
            comp = {
                "status": "proposed",
                "comparison_id": None,
                "arms": [f"Current {target_ad_id} copy", f"{target_ad_id} with approved single offer line"],
                "varied": ["offer/delivery copy"],
                "held_fixed": ["price", "placement", "audience"],
                "decision_rule": decision_rule,
            }
            comp.update(parse_test_feasibility(question, request, leftover, candidates))
            proposed_comps.append(comp)
        return creative_recs, proposed_comps

    # Case 3: Follow-up to a completed A/B test isolating a single element (e.g. still framing)
    if ab_rows and any(k in ql for k in ("isolate", "follow-up", "framing", "still", "cup")):
        if need_creative:
            creative_recs.append(
                {
                    "ad_variant_id": target_ad_id,
                    "element": "visual framing",
                    "reference": target_ad.get("media_path") or "",
                    "proposed_change": f"Create a matched variant of {target_ad_id} changing only the tested visual element while holding product flavor, caption, and offer fixed.",
                    "reason": f"Completed comparison {ab_rows[0]['comparison_id']} changed multiple variables simultaneously.",
                    "source_id": target_ad_id or ab_rows[0]["comparison_id"],
                }
            )
        if need_test:
            comp = {
                "status": "proposed",
                "comparison_id": None,
                "arms": [f"Current {target_ad_id} creative", f"Matched {target_ad_id} variant isolating one visual change"],
                "varied": ["single visual element"],
                "held_fixed": ["flavor/offer", "caption", "audience", "placement", "arm spend"],
                "decision_rule": decision_rule,
            }
            comp.update(parse_test_feasibility(question, request, leftover, candidates))
            proposed_comps.append(comp)
        return creative_recs, proposed_comps

    # Case 4: General copy/sentence/creative test on target ad
    ad_copy = (target_ad.get("ad_copy") or "").strip()
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", ad_copy) if s.strip()]
    ref_line = sentences[1] if len(sentences) > 1 else (sentences[0] if sentences else "")
    if need_creative:
        rec: dict[str, Any] = {
            "ad_variant_id": target_ad_id,
            "element": "ad copy",
            "proposed_change": f"Test a clearer action/verification instruction in {target_ad_id} while keeping the remaining creative fixed.",
        }
        if ref_line:
            rec["reference"] = ref_line
        if target_ad_id:
            rec["source_id"] = target_ad_id
        creative_recs.append(rec)
    if need_test:
        comp = {
            "status": "proposed",
            "comparison_id": None,
            "arms": [f"Current {target_ad_id} copy", f"{target_ad_id} with revised copy instruction"],
            "varied": ["copy instruction"],
            "held_fixed": ["media asset", "CTA", "audience", "placement", "arm spend"],
            "decision_rule": decision_rule,
        }
        comp.update(parse_test_feasibility(question, request, leftover, candidates))
        proposed_comps.append(comp)
    return creative_recs, proposed_comps


def evidence_json(
    request: dict[str, str],
    candidates: list[dict[str, Any]],
    ineligible_deliveries: list[dict[str, Any]],
    peer_deliveries: list[dict[str, Any]],
    ads: dict[str, dict[str, Any]],
    ab_rows: list[dict[str, Any]],
    video_segments: list[dict[str, Any]],
    creative_recs: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Build deduplicated evidence_refs_json grounded in retrieved database records."""
    refs: list[dict[str, str]] = []
    seen: set[str] = set()

    def add_ref(source_id: str | None, detail: str) -> None:
        if not source_id or source_id in seen:
            return
        seen.add(source_id)
        refs.append({"source_id": source_id, "detail": detail})

    add_ref(
        request["case_id"],
        f"Objective {request['objective']}; evidence cutoff {request['as_of']}; budget ${request['budget_usd']}.",
    )

    for comp_id in sorted({r["comparison_id"] for r in ab_rows}):
        add_ref(comp_id, f"Completed A/B comparison {comp_id} reported by {request['as_of']}.")

    for candidate in candidates:
        add_ref(
            candidate["scope_id"],
            f"Eligible {candidate['region'] or candidate['country']} placement with spend cap ${candidate['scope_cap']}.",
        )
        if candidate["outcome_report_id"]:
            add_ref(
                candidate["outcome_report_id"],
                f"Qualifying outcome evidence for {candidate['ad_id']} in {candidate['region'] or candidate['country']}.",
            )
        if candidate["secondary_report_id"]:
            add_ref(
                candidate["secondary_report_id"],
                f"{request['secondary_metric']} evidence for {candidate['ad_id']} in {candidate['region'] or candidate['country']}.",
            )
        if candidate["limit_id"]:
            add_ref(candidate["limit_id"], candidate["limit_reason"])
        add_ref(
            candidate["delivery_id"],
            f"Historical delivery for {candidate['ad_id']}: ${candidate['spend_usd']} spent.",
        )

    # Include ineligible-scope deliveries for this case when present before cutoff.
    for row in ineligible_deliveries:
        add_ref(
            row["delivery_id"],
            f"Ineligible-scope delivery for {row['ad_id']} in {row['region'] or row['country']} (${row['spend_usd']} spent).",
        )

    # Include creative source IDs referenced in deliveries, creative recommendations, or peer benchmarks.
    ql = normalize_question_text(request["question"])
    creative_focused = bool(creative_recs or comparisons or ab_rows or video_segments) or any(
        w in ql for w in ("copy", "creative", "message", "video", "still", "image", "peer", "borrow", "route", "dealer", "cta")
    )
    delivery_ad_ids = {c["ad_id"] for c in candidates} | {r["ad_id"] for r in ineligible_deliveries}
    if creative_focused:
        for ad_id in sorted(delivery_ad_ids):
            ad = ads.get(ad_id)
            if ad:
                add_ref(ad_id, f"{ad['brand']} {ad['ad_source']} creative ({ad['cta'] or 'no CTA'}).")

    for rec in creative_recs:
        for key in ("ad_variant_id", "source_id"):
            val = rec.get(key)
            if isinstance(val, str) and val in ads:
                ad = ads[val]
                add_ref(val, f"{ad['brand']} {ad['ad_source']} creative ({ad['cta'] or 'no CTA'}).")

    # Include peer ads and peer deliveries when relevant to the request or peer creatives.
    if peer_deliveries and any(
        w in ql for w in ("peer", "borrow", "benchmark") + tuple((ads[p["ad_id"]]["brand"].lower()) for p in peer_deliveries if p["ad_id"] in ads)
    ):
        for p in peer_deliveries:
            ad = ads.get(p["ad_id"])
            if ad:
                add_ref(p["ad_id"], f"Peer creative from {ad['brand']} ({ad['cta'] or 'no CTA'}).")
            add_ref(
                p["delivery_id"],
                f"Peer delivery for {p['ad_id']} in {p['region'] or p['country']} (${p['spend_usd']} spent).",
            )

    for seg in video_segments:
        add_ref(
            seg["segment_report_id"],
            f"Video segment {seg['timestamp_range']} for {seg['ad_id']}: {seg['cta_clicks']} CTA clicks across {seg['playbacks_at_start']} starts.",
        )

    return refs


def deterministic_rationale(
    request: dict[str, str],
    allocations: list[dict[str, Any]],
    leftover: float,
    comparisons: list[dict[str, Any]],
) -> str:
    if not allocations:
        base = "Leave the budget unallocated because no eligible placement has confirmed primary evidence and a confirmed secondary-metric pass by the cutoff."
    else:
        funded = ", ".join(f"{row['ad_variant_id']} in {row['scope']['scope_id']}" for row in allocations)
        leftover_text = f" Leave ${leftover:.2f} unallocated after applicable spend caps." if leftover else " The full eligible rollout budget is allocated."
        base = f"Fund {funded}; each selected placement passed the confirmed secondary-metric guardrail and was ranked by the requested {request['objective']} objective.{leftover_text}"
    if comparisons:
        analyzed = [c["comparison_id"] for c in comparisons if c.get("status") == "analyzed" and c.get("comparison_id")]
        proposed = [c for c in comparisons if c.get("status") == "proposed"]
        parts = [base]
        if analyzed:
            parts.append(f"Completed comparison(s) {', '.join(analyzed)} inform the choice.")
        if proposed:
            parts.append("A controlled follow-up test is proposed for future evaluation.")
        return " ".join(parts)
    return base


def literal_facts(text: str) -> set[str]:
    """Return normalized IDs and numeric claims which must match canonical text."""
    facts: set[str] = set()
    for match in re.findall(r"\b(?:ad|scope|delivery|case|campaign|ab-test|video-segment)[_-]\d+\b", text, flags=re.IGNORECASE):
        facts.add(match.lower())
    for num in re.findall(r"\$?\b\d+(?:\.\d+)?%?", text):
        cleaned = num.lstrip("$").rstrip("%")
        val = float(cleaned)
        facts.add(str(int(val)) if val.is_integer() else str(val))
    return facts


BEDROCK_MODEL_ID = "openai.gpt-oss-120b-1:0"
ALLOWED_CREATIVE_KEYS = ("ad_variant_id", "element", "reference", "proposed_change", "reason", "source_id")
_THREAD_LOCAL = threading.local()
_USAGE_LOCK = threading.Lock()


def _get_bedrock_client() -> Any:
    client = getattr(_THREAD_LOCAL, "bedrock_client", None)
    if client is None:
        load_local_env()
        try:
            import boto3
        except ImportError as exc:
            raise RuntimeError("Install boto3 in the active virtual environment.") from exc
        if not os.environ.get("AWS_BEARER_TOKEN_BEDROCK"):
            raise RuntimeError("AWS_BEARER_TOKEN_BEDROCK is required for the Bedrock writer.")
        client = boto3.client("bedrock-runtime", region_name=os.environ.get("AWS_REGION", "us-east-1"))
        _THREAD_LOCAL.bedrock_client = client
    return client


def _record_usage(usage_totals: dict[str, Any] | None, usage: dict[str, int], fallback: bool = False) -> None:
    if usage_totals is None:
        return
    with _USAGE_LOCK:
        usage_totals["calls"] += 1
        usage_totals["inputTokens"] += usage.get("inputTokens", 0)
        usage_totals["outputTokens"] += usage.get("outputTokens", 0)
        if fallback:
            usage_totals["fallbacks"] += 1


def _call_bedrock_json(system_text: str, user_payload: dict[str, Any], max_tokens: int = 1400) -> tuple[dict[str, Any], dict[str, int]]:
    client = _get_bedrock_client()
    last_exc: Exception | None = None
    for attempt in range(3):
        try:
            response = client.converse(
                modelId=BEDROCK_MODEL_ID,
                system=[{"text": system_text}],
                messages=[{"role": "user", "content": [{"text": json.dumps(user_payload, ensure_ascii=False, separators=(",", ":"))}]}],
                inferenceConfig={"maxTokens": max_tokens, "temperature": 0.1},
            )
            blocks = response["output"]["message"]["content"]
            text = "".join(block.get("text", "") for block in blocks).strip()
            if not text:
                raise RuntimeError(f"Bedrock writer returned no text blocks; block keys: {[sorted(block) for block in blocks]}")
            fenced = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I).strip()
            match = re.search(r"\{.*\}\s*$", fenced, flags=re.S)
            payload = json.loads(match.group(0) if match else fenced)
            usage = response.get("usage", {})
            return payload, {
                "inputTokens": int(usage.get("inputTokens", 0)),
                "outputTokens": int(usage.get("outputTokens", 0)),
            }
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt < 2:
                time.sleep(0.8 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def bedrock_rationale(canonical_rationale: str, usage_totals: dict[str, Any] | None = None) -> str:
    try:
        payload, usage = _call_bedrock_json(
            "You write only factual decision rationales from supplied structured facts.",
            {
                "instruction": "Paraphrase the supplied canonical rationale in one or two concise sentences. Do not add any fact, number, ID, metric, comparison, or claim. Do not explain your reasoning. Return JSON only with one key: rationale.",
                "canonical_rationale": canonical_rationale,
            },
            max_tokens=1200,
        )
    except Exception:  # noqa: BLE001
        _record_usage(usage_totals, {}, fallback=True)
        return canonical_rationale
    rationale = payload.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        _record_usage(usage_totals, usage, fallback=True)
        return canonical_rationale
    rationale = rationale.strip()
    if literal_facts(rationale) != literal_facts(canonical_rationale):
        _record_usage(usage_totals, usage, fallback=True)
        return canonical_rationale
    _record_usage(usage_totals, usage, fallback=False)
    return rationale


def bedrock_enrich_creative_and_tests(
    request: dict[str, str],
    relevant_ads: list[dict[str, Any]],
    allocations: list[dict[str, Any]],
    leftover: float,
    video_segments: list[dict[str, Any]],
    ab_rows: list[dict[str, Any]],
    creative_recs: list[dict[str, Any]],
    proposed_comps: list[dict[str, Any]],
    usage_totals: dict[str, Any] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Use Bedrock to write natural creative edits and proposed test designs grounded in verified IDs."""
    if not creative_recs and not proposed_comps:
        return creative_recs, proposed_comps
    try:
        payload, usage = _call_bedrock_json(
            "You are a marketing strategist. Return strict JSON matching the requested schema using only the provided IDs and facts.",
            {
                "instruction": (
                    "Refine the prose in baseline_creative_recommendations (keep exact array length, exact ad_variant_id, "
                    "and exact source_id; use only keys: ad_variant_id, element, reference, proposed_change, reason, source_id) "
                    "and baseline_proposed_comparison (arms, varied, held_fixed, decision_rule). "
                    "Do not invent budget splits, metrics, or extra items. Return JSON with keys: "
                    "creative_recommendations (array) and proposed_comparison (object or null)."
                ),
                "question": request["question"],
                "approved_allocations": allocations,
                "unallocated_budget_usd": int(leftover) if leftover.is_integer() else leftover,
                "ads": relevant_ads,
                "video_segments": video_segments,
                "baseline_creative_recommendations": creative_recs,
                "baseline_proposed_comparison": proposed_comps[0] if proposed_comps else None,
            },
        )
    except Exception:  # noqa: BLE001
        _record_usage(usage_totals, {}, fallback=True)
        return creative_recs, proposed_comps

    _record_usage(usage_totals, usage, fallback=False)
    new_creative = payload.get("creative_recommendations")
    if isinstance(new_creative, list) and len(new_creative) == len(creative_recs):
        sanitized: list[dict[str, Any]] = []
        valid = True
        for base_item, item in zip(creative_recs, new_creative):
            if not isinstance(item, dict):
                valid = False
                break
            if not isinstance(item.get("element"), str) or not isinstance(item.get("proposed_change"), str):
                valid = False
                break
            merged_item = {k: item[k] for k in ALLOWED_CREATIVE_KEYS if k in item and item[k] is not None}
            merged_item["ad_variant_id"] = base_item.get("ad_variant_id")
            if "source_id" in base_item:
                merged_item["source_id"] = base_item["source_id"]
            sanitized.append(merged_item)
        if valid and sanitized:
            creative_recs = sanitized

    new_prop = payload.get("proposed_comparison")
    if isinstance(new_prop, dict) and proposed_comps:
        merged = {**proposed_comps[0]}
        for key in ("arms", "varied", "held_fixed"):
            val = new_prop.get(key)
            if isinstance(val, list) and val and all(isinstance(x, str) for x in val):
                merged[key] = val
        if isinstance(new_prop.get("decision_rule"), str) and new_prop["decision_rule"].strip():
            merged["decision_rule"] = new_prop["decision_rule"].strip()
        proposed_comps = [merged]

    return creative_recs, proposed_comps


def build_record(
    request: dict[str, str],
    dataset: Path,
    writer: str,
    usage_totals: dict[str, int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    candidates = retrieve_candidates(request, dataset)
    ineligible = retrieve_ineligible_deliveries(request, dataset)
    ab_rows = retrieve_ab_tests(request, dataset)
    video_segments = retrieve_video_segments(request, dataset)
    peer_deliveries = retrieve_peer_deliveries(request, dataset)

    referenced_ad_ids = (
        {c["ad_id"] for c in candidates}
        | {r["ad_id"] for r in ineligible}
        | {r["ad_id"] for r in ab_rows}
        | {s["ad_id"] for s in video_segments}
        | {p["ad_id"] for p in peer_deliveries}
    )
    ads = retrieve_ads(request, dataset, referenced_ad_ids)

    allocations, leftover = allocate(request, candidates)
    metrics = metrics_json(request, candidates)
    analyzed_comps = build_analyzed_comparisons(request, ab_rows)
    creative_recs, proposed_comps = build_creative_and_proposed_test(
        request, candidates, allocations, ads, peer_deliveries, ab_rows, video_segments, leftover
    )
    if writer == "bedrock" and (creative_recs or proposed_comps):
        relevant_ads = [ads[ad_id] for ad_id in sorted(referenced_ad_ids) if ad_id in ads]
        creative_recs, proposed_comps = bedrock_enrich_creative_and_tests(
            request,
            relevant_ads,
            allocations,
            leftover,
            video_segments,
            ab_rows,
            creative_recs,
            proposed_comps,
            usage_totals=usage_totals,
        )

    comparisons = analyzed_comps + proposed_comps
    evidence_refs = evidence_json(
        request,
        candidates,
        ineligible,
        peer_deliveries,
        ads,
        ab_rows,
        video_segments,
        creative_recs,
        comparisons,
    )
    rationale = deterministic_rationale(request, allocations, leftover, comparisons)
    if writer == "bedrock":
        rationale = bedrock_rationale(rationale, usage_totals=usage_totals)

    record = {
        "case_id": request["case_id"],
        "allocations_json": allocations,
        "unallocated_budget_usd": int(leftover) if leftover.is_integer() else leftover,
        "decision_metrics_json": metrics,
        "creative_recommendations_json": creative_recs,
        "comparisons_json": comparisons,
        "evidence_refs_json": evidence_refs,
        "rationale": rationale,
    }
    validate_record(record, request, candidates)
    return record, candidates


def validate_record(record: dict[str, Any], request: dict[str, str], candidates: list[dict[str, Any]]) -> None:
    if not all(isinstance(record[field], list) for field in OUTPUT_FIELDS if field.endswith("_json")):
        raise ValueError("Every JSON output field must be an array")
    allocated = sum(float(row["allocation_usd"]) for row in record["allocations_json"])
    if round(allocated + float(record["unallocated_budget_usd"]), 2) != round(float(request["budget_usd"]), 2):
        raise ValueError("Allocation and unallocated budget do not reconcile")
    known = {(candidate["ad_id"], candidate["scope_id"]): candidate for candidate in candidates}
    for allocation in record["allocations_json"]:
        candidate = known.get((allocation["ad_variant_id"], allocation["scope"]["scope_id"]))
        if candidate is None or not candidate_is_fundable(request, candidate):
            raise ValueError("Allocation uses an ineligible or unsupported candidate")


def write_output(records: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS, lineterminator="\n")
        writer.writeheader()
        for record in records:
            writer.writerow(
                {
                    field: json_cell(record[field]) if field.endswith("_json") else record[field]
                    for field in OUTPUT_FIELDS
                }
            )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--requests", type=Path, default=Path("dataset/sample_marketing_requests.csv"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--output", type=Path, default=Path("/tmp/hybrid_pipeline_output.csv"))
    parser.add_argument("--case-id")
    parser.add_argument("--writer", choices=("deterministic", "bedrock"), default="deterministic")
    parser.add_argument("--workers", type=int, default=0, help="Worker threads (default: 8 for bedrock, 1 for deterministic).")
    parser.add_argument("--usage-json", type=Path)
    parser.add_argument("--debug-json", type=Path)
    args = parser.parse_args()

    requests = load_requests(args.requests)
    if args.case_id:
        requests = [row for row in requests if row["case_id"] == args.case_id]
        if not requests:
            parser.error(f"No request found for {args.case_id}")

    workers = args.workers or (8 if args.writer == "bedrock" else 1)
    usage_totals: dict[str, Any] = {
        "model_id": BEDROCK_MODEL_ID if args.writer == "bedrock" else "none",
        "requests": len(requests),
        "calls": 0,
        "fallbacks": 0,
        "inputTokens": 0,
        "outputTokens": 0,
    }

    def run_one(request: dict[str, str]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        record, candidates = build_record(request, args.dataset, args.writer, usage_totals=usage_totals)
        print(f"planned {request['case_id']}", file=sys.stderr)
        return record, candidates

    if workers > 1 and len(requests) > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(run_one, requests))
    else:
        results = [run_one(request) for request in requests]

    records = [record for record, _ in results]
    debug = {
        request["case_id"]: {"candidates": candidates, "record": record}
        for request, (record, candidates) in zip(requests, results)
    }
    write_output(records, args.output)
    if args.debug_json:
        args.debug_json.parent.mkdir(parents=True, exist_ok=True)
        args.debug_json.write_text(json.dumps(debug, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.usage_json:
        args.usage_json.parent.mkdir(parents=True, exist_ok=True)
        args.usage_json.write_text(json.dumps(usage_totals, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} plan(s) to {args.output}")
    if args.writer == "bedrock":
        print(f"Bedrock usage: {usage_totals}")


if __name__ == "__main__":
    main()
