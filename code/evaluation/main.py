#!/usr/bin/env python3
"""Accuracy and contract evaluator for campaign allocation outputs."""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import subprocess
import sys
from pathlib import Path
from typing import Any


EXPECTED_HEADER = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def parse_json_array(raw: str, column: str, case_id: str) -> tuple[list[Any], list[str]]:
    """Parse a JSON-array CSV cell and flag formatting or type violations."""
    errors: list[str] = []
    if "\n" in raw or "\r" in raw:
        errors.append(f"{case_id}: {column} contains multiline JSON")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return [], [f"{case_id}: {column} invalid JSON ({exc})"]
    if not isinstance(parsed, list):
        return [], [f"{case_id}: {column} is not a JSON array"]
    return parsed, errors


def normalize_allocations(items: list[dict[str, Any]]) -> list[tuple[str, str, float]]:
    return sorted(
        (
            str(item.get("ad_variant_id", "")),
            str((item.get("scope") or {}).get("scope_id", "")),
            round(float(item.get("allocation_usd", 0)), 2),
        )
        for item in items
    )


def normalize_metrics(items: list[dict[str, Any]]) -> dict[tuple[str, str], tuple[Any, ...]]:
    normalized: dict[tuple[str, str], tuple[Any, ...]] = {}
    for item in items:
        key = (
            str(item.get("ad_variant_id", "")),
            str((item.get("scope") or {}).get("scope_id", "")),
        )
        primary = item.get("primary") or {}
        secondary = item.get("secondary") or {}
        normalized[key] = (
            primary.get("name"),
            primary.get("value"),
            primary.get("status"),
            secondary.get("name"),
            secondary.get("value"),
            secondary.get("status"),
            secondary.get("meets_limit"),
        )
    return normalized


def load_eligible_scopes(dataset: Path) -> set[tuple[str, str]]:
    conn = sqlite3.connect(dataset / "case_scopes.sqlite")
    rows = conn.execute("SELECT case_id, scope_id FROM case_scopes WHERE eligible = 1").fetchall()
    conn.close()
    return {(str(case_id), str(scope_id)) for case_id, scope_id in rows}


def load_csv_rows(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return list(reader.fieldnames or []), list(reader)


def _creative_signature(items: list[dict[str, Any]]) -> list[tuple[Any, Any]]:
    return sorted(
        (item.get("ad_variant_id"), item.get("source_id"))
        for item in items
    )


def _comparison_signature(items: list[dict[str, Any]]) -> list[tuple[Any, ...]]:
    return sorted(
        (
            item.get("status"),
            item.get("comparison_id"),
            item.get("estimated_cost_usd"),
            item.get("available_for_test_usd"),
            item.get("fits_budget"),
            item.get("fits_deadline"),
        )
        for item in items
    )


def compare_records(pairs: list[tuple[str, dict[str, Any], dict[str, Any]]]) -> dict[str, Any]:
    """Compare predicted structured records against gold labels."""
    n = len(pairs)
    counts = {
        "allocations_exact": 0,
        "allocations_unordered": 0,
        "unallocated_budget": 0,
        "decision_metrics": 0,
        "creative_recommendations_structural": 0,
        "creative_recommendations_exact": 0,
        "comparisons_structural": 0,
        "comparisons_exact": 0,
        "evidence_source_id_recall": 0,
    }
    mismatches: dict[str, list[str]] = {
        "allocations_unordered": [],
        "decision_metrics": [],
        "creative_recommendations_structural": [],
        "comparisons_structural": [],
        "evidence_refs": [],
    }

    for record_id, pred, gold in pairs:
        p_alloc = pred["allocations_json"]
        g_alloc = gold["allocations_json"]
        if p_alloc == g_alloc:
            counts["allocations_exact"] += 1
        if normalize_allocations(p_alloc) == normalize_allocations(g_alloc):
            counts["allocations_unordered"] += 1
        else:
            mismatches["allocations_unordered"].append(record_id)

        if round(float(pred["unallocated_budget_usd"]), 2) == round(float(gold["unallocated_budget_usd"]), 2):
            counts["unallocated_budget"] += 1

        if normalize_metrics(pred["decision_metrics_json"]) == normalize_metrics(gold["decision_metrics_json"]):
            counts["decision_metrics"] += 1
        else:
            mismatches["decision_metrics"].append(record_id)

        p_creative = pred["creative_recommendations_json"]
        g_creative = gold["creative_recommendations_json"]
        if p_creative == g_creative:
            counts["creative_recommendations_exact"] += 1
        p_cr_sig = [(x.get("ad_variant_id"), x.get("source_id") if g_creative and g_creative[0].get("source_id") else None) for x in p_creative]
        g_cr_sig = [(x.get("ad_variant_id"), x.get("source_id")) for x in g_creative]
        if len(p_creative) == len(g_creative) and sorted(p_cr_sig) == sorted(g_cr_sig):
            counts["creative_recommendations_structural"] += 1
        else:
            mismatches["creative_recommendations_structural"].append(record_id)

        p_comp = pred["comparisons_json"]
        g_comp = gold["comparisons_json"]
        if p_comp == g_comp:
            counts["comparisons_exact"] += 1
        if _comparison_signature(p_comp) == _comparison_signature(g_comp):
            counts["comparisons_structural"] += 1
        else:
            mismatches["comparisons_structural"].append(record_id)

        p_evid_ids = {item.get("source_id") for item in pred["evidence_refs_json"]}
        g_evid_ids = {item.get("source_id") for item in gold["evidence_refs_json"]}
        if g_evid_ids.issubset(p_evid_ids):
            counts["evidence_source_id_recall"] += 1
        else:
            mismatches["evidence_refs"].append(record_id)

    return {
        "gold_cases": n,
        "scores": {k: {"matched": v, "total": n, "pct": round(v * 100 / n, 2) if n else 0.0} for k, v in counts.items()},
        "mismatches": mismatches,
    }


def decode_csv_record(row: dict[str, str]) -> dict[str, Any]:
    return {
        field: json.loads(row[field]) if field.endswith("_json") else row[field]
        for field in EXPECTED_HEADER
    }


def evaluate_augmented(jsonl_paths: list[Path], dataset_dir: Path, writer: str) -> dict[str, Any]:
    """Run code/main.py's build_record on augmented JSONL records and score accuracy."""
    code_dir = Path(__file__).resolve().parents[1]
    if str(code_dir) not in sys.path:
        sys.path.insert(0, str(code_dir))
    from main import build_record  # noqa: PLC0415

    eligible_scopes = load_eligible_scopes(dataset_dir)
    pairs: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
    contract_errors: list[str] = []
    budget_ok = 0
    eligibility_ok = 0
    total = 0

    for path in jsonl_paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                total += 1
                item = json.loads(line)
                aug_id = str(item.get("augmentation_id") or f"{item['source_case_id']}#{total}")
                req = {**item["request"], "question": item["augmented_question"]}
                pred, _ = build_record(req, dataset_dir, writer)
                gold = item["label"]

                allocated = sum(float(a["allocation_usd"]) for a in pred["allocations_json"])
                unalloc = float(pred["unallocated_budget_usd"])
                if round(allocated + unalloc, 2) == round(float(req["budget_usd"]), 2):
                    budget_ok += 1
                else:
                    contract_errors.append(f"{aug_id}: budget reconciliation failed")

                case_id = str(req["case_id"])
                if all((case_id, str((a.get("scope") or {}).get("scope_id", ""))) in eligible_scopes for a in pred["allocations_json"]):
                    eligibility_ok += 1
                else:
                    contract_errors.append(f"{aug_id}: allocation uses ineligible scope")

                pairs.append((aug_id, pred, gold))

    return {
        "total_requests": total,
        "predicted_rows": len(pairs),
        "budget_reconciled": budget_ok,
        "eligibility_passed": eligibility_ok,
        "contract_error_count": len(contract_errors),
        "contract_errors": contract_errors[:20],
        "accuracy": compare_records(pairs),
    }


def evaluate(
    requests_path: Path,
    predictions_path: Path,
    dataset_dir: Path,
    gold_path: Path | None,
) -> dict[str, Any]:
    _, requests = load_csv_rows(requests_path)
    header, pred_rows = load_csv_rows(predictions_path)

    contract_errors: list[str] = []
    if header != EXPECTED_HEADER:
        contract_errors.append(f"Header mismatch: got {header}, expected {EXPECTED_HEADER}")

    req_by_id = {row["case_id"]: row for row in requests}
    pred_by_id = {row["case_id"]: row for row in pred_rows}

    if len(pred_rows) != len(requests):
        contract_errors.append(f"Row count mismatch: got {len(pred_rows)}, expected {len(requests)}")
    missing_ids = sorted(set(req_by_id) - set(pred_by_id))
    extra_ids = sorted(set(pred_by_id) - set(req_by_id))
    if missing_ids:
        contract_errors.append(f"Missing case_ids: {missing_ids[:10]}")
    if extra_ids:
        contract_errors.append(f"Unexpected case_ids: {extra_ids[:10]}")

    eligible_scopes = load_eligible_scopes(dataset_dir)
    budget_ok = 0
    eligibility_ok = 0

    for case_id, req in req_by_id.items():
        pred = pred_by_id.get(case_id)
        if not pred:
            continue
        parsed_cols: dict[str, list[Any]] = {}
        for col in EXPECTED_HEADER:
            if col.endswith("_json"):
                parsed, errs = parse_json_array(pred[col], col, case_id)
                parsed_cols[col] = parsed
                contract_errors.extend(errs)

        allocs = parsed_cols.get("allocations_json", [])
        try:
            unalloc = float(pred["unallocated_budget_usd"])
            allocated = sum(float(item["allocation_usd"]) for item in allocs)
            expected_budget = float(req["budget_usd"])
            if round(allocated + unalloc, 2) == round(expected_budget, 2):
                budget_ok += 1
            else:
                contract_errors.append(
                    f"{case_id}: budget mismatch ({allocated} + {unalloc} != {expected_budget})"
                )
        except (KeyError, TypeError, ValueError) as exc:
            contract_errors.append(f"{case_id}: invalid budget/allocation numbers ({exc})")

        if all((case_id, str((item.get("scope") or {}).get("scope_id", ""))) in eligible_scopes for item in allocs):
            eligibility_ok += 1
        else:
            contract_errors.append(f"{case_id}: allocation uses ineligible scope")

        if not (pred.get("rationale") or "").strip():
            contract_errors.append(f"{case_id}: empty rationale")

    summary: dict[str, Any] = {
        "total_requests": len(requests),
        "predicted_rows": len(pred_rows),
        "budget_reconciled": budget_ok,
        "eligibility_passed": eligibility_ok,
        "contract_error_count": len(contract_errors),
        "contract_errors": contract_errors[:20],
    }

    if gold_path is not None:
        _, gold_rows = load_csv_rows(gold_path)
        pairs = [
            (row["case_id"], decode_csv_record(pred_by_id[row["case_id"]]), decode_csv_record(row))
            for row in gold_rows
            if row["case_id"] in pred_by_id
        ]
        summary["accuracy"] = compare_records(pairs)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate allocation predictions and sample accuracy.")
    parser.add_argument("--requests", type=Path, default=Path("dataset/sample_marketing_requests.csv"))
    parser.add_argument("--predictions", type=Path, default=Path("/tmp/sample_pred.csv"))
    parser.add_argument("--dataset", type=Path, default=Path("dataset"))
    parser.add_argument("--gold", type=Path, default=Path("dataset/sample_output.csv"))
    parser.add_argument("--augmented", type=Path, nargs="+", help="One or more augmented JSONL files to evaluate directly.")
    parser.add_argument("--no-gold", action="store_true", help="Skip ground-truth comparison (for scored 500-row runs).")
    parser.add_argument("--run-agent", action="store_true", help="Run code/main.py before evaluating.")
    parser.add_argument("--writer", choices=("deterministic", "bedrock"), default="deterministic")
    parser.add_argument("--json", action="store_true", help="Print full JSON report.")
    args = parser.parse_args()

    if args.augmented:
        report = evaluate_augmented(args.augmented, args.dataset, args.writer)
    else:
        if args.run_agent:
            subprocess.run(
                [
                    sys.executable,
                    "code/main.py",
                    "--requests",
                    str(args.requests),
                    "--dataset",
                    str(args.dataset),
                    "--output",
                    str(args.predictions),
                    "--writer",
                    args.writer,
                ],
                check=True,
            )

        gold_path = None if args.no_gold else args.gold
        report = evaluate(args.requests, args.predictions, args.dataset, gold_path)

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"Requests: {report['total_requests']} | Predicted: {report['predicted_rows']}")
        print(f"Budget reconciled: {report['budget_reconciled']}/{report['total_requests']}")
        print(f"Eligible scopes: {report['eligibility_passed']}/{report['total_requests']}")
        print(f"Contract errors: {report['contract_error_count']}")
        if report["contract_errors"]:
            for err in report["contract_errors"]:
                print(f"  - {err}")
        if "accuracy" in report:
            acc = report["accuracy"]
            print(f"\nSample Accuracy ({acc['gold_cases']} gold cases):")
            for metric, stats in acc["scores"].items():
                print(f"  {metric}: {stats['matched']}/{stats['total']} ({stats['pct']}%)")
            print("\nMismatched cases by category:")
            for category, cases in acc["mismatches"].items():
                print(f"  {category}: {cases}")

    if report["contract_error_count"] > 0:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
