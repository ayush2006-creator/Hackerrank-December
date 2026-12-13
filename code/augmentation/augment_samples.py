#!/usr/bin/env python3
"""Create label-preserving training variants from worked sample plans.

This tool never alters the official sample or scored datasets.  It adds
instruction-context variants around each sample question while retaining the
original structured request, source case ID, and exact worked-plan label.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


VARIANTS = (
    (
        "decision_context",
        "Decision request:\n{question}\n\n"
        "Use the request's published cutoff, budget, objective, qualifying "
        "event, and secondary guardrail when forming the plan.",
    ),
    (
        "evidence_first",
        "Client brief:\n{question}\n\n"
        "Return an evidence-backed allocation. Respect every structured "
        "eligibility, budget, timing, and guardrail field supplied with this "
        "request.",
    ),
)


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def parse_label(row: dict[str, str]) -> dict[str, Any]:
    label: dict[str, Any] = {"case_id": row["case_id"]}
    for field, value in row.items():
        if field == "case_id":
            continue
        if field == "unallocated_budget_usd":
            label[field] = float(value)
        elif field.endswith("_json"):
            label[field] = json.loads(value)
        else:
            label[field] = value
    return label


def build_records(
    requests: list[dict[str, str]], labels_by_case: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for request in requests:
        case_id = request["case_id"]
        if case_id not in labels_by_case:
            raise ValueError(f"Missing worked-plan label for {case_id}")
        base = {
            "source_case_id": case_id,
            "request": request,
            "label": labels_by_case[case_id],
            "label_preserving": True,
        }
        records.append(
            {
                **base,
                "augmentation_id": f"{case_id}__original",
                "augmentation_type": "original",
                "augmented_question": request["question"],
            }
        )
        for name, template in VARIANTS:
            records.append(
                {
                    **base,
                    "augmentation_id": f"{case_id}__{name}",
                    "augmentation_type": name,
                    "augmented_question": template.format(question=request["question"]),
                }
            )
    return records


def write_jsonl(records: list[dict[str, Any]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")))
            handle.write("\n")


def validate(records: list[dict[str, Any]], source_count: int) -> None:
    expected = source_count * (len(VARIANTS) + 1)
    if len(records) != expected:
        raise ValueError(f"Expected {expected} records, found {len(records)}")
    ids = [record["augmentation_id"] for record in records]
    if len(ids) != len(set(ids)):
        raise ValueError("Augmentation IDs are not unique")
    for record in records:
        request = record["request"]
        label = record["label"]
        if request["case_id"] != record["source_case_id"]:
            raise ValueError("Source case does not match request case")
        if label["case_id"] != record["source_case_id"]:
            raise ValueError("Source case does not match label case")
        if not record["augmented_question"].strip():
            raise ValueError("Augmented question is blank")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--requests",
        type=Path,
        default=Path("dataset/sample_marketing_requests.csv"),
    )
    parser.add_argument(
        "--labels", type=Path, default=Path("dataset/sample_output.csv")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("code/augmentation/generated/sample_plan_augmentation.jsonl"),
    )
    args = parser.parse_args()

    requests = load_csv(args.requests)
    labels = {row["case_id"]: parse_label(row) for row in load_csv(args.labels)}
    records = build_records(requests, labels)
    validate(records, len(requests))
    write_jsonl(records, args.output)
    print(f"Wrote {len(records)} records to {args.output}")


if __name__ == "__main__":
    main()
