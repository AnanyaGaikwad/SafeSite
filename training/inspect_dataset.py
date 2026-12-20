#!/usr/bin/env python3
"""
Inspect an Ultralytics-style NDJSON dataset file (Construction PPE).

Each line is one JSON object: a single ``type: dataset`` header row, then many
``type: image`` rows with URLs, dimensions, split, and annotation boxes.

Run from the project root::

    source .venv/bin/activate && python training/inspect_dataset.py
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

# ---------------------------------------------------------------------------
# Paths (defaults assume this file lives in training/)
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_NDJSON = PROJECT_ROOT / "dataset" / "raw" / "construction-ppe.ndjson"

# How many malformed JSON lines to list in the report.
PARSE_ERROR_SAMPLE_LIMIT = 5


@dataclass
class AuditResult:
    """Numbers computed only from parsing the NDJSON file."""

    total_images: int = 0
    split_counts: dict[str, int] = field(default_factory=dict)
    width_min: int | None = None
    width_max: int | None = None
    height_min: int | None = None
    height_max: int | None = None
    width_median: float | None = None
    height_median: float | None = None
    class_counts: dict[int, int] = field(default_factory=dict)
    class_names: dict[str, str] = field(default_factory=dict)
    missing_url: int = 0
    empty_url: int = 0
    no_annotations: int = 0
    parse_error_count: int = 0
    parse_error_samples: list[tuple[int, str]] = field(default_factory=list)
    extra_dataset_lines: int = 0
    unknown_types: Counter[str] = field(default_factory=Counter)
    dataset_name: str | None = None


def read_ndjson_lines(
    path: Path,
) -> Iterator[tuple[int, dict[str, Any] | None, str | None]]:
    """
  Yield ``(line_number, record, error_msg)`` for each line in the file.

  * On success, ``record`` is a dict and ``error_msg`` is ``None``.
  * On invalid JSON, ``record`` is ``None`` and ``error_msg`` describes the failure.
    """
    with path.open(encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                yield line_number, json.loads(stripped), None
            except json.JSONDecodeError as exc:
                yield line_number, None, str(exc)


def partition_records(
    records: Iterator[tuple[int, dict[str, Any] | None, str | None]],
) -> tuple[
    dict[str, Any] | None,
    list[dict[str, Any]],
    int,
    Counter[str],
    list[tuple[int, str]],
]:
    """
    Split parsed lines into dataset header, image rows, and bookkeeping.

    Returns:
        dataset_record — first ``type: dataset`` line (last one wins if several)
        image_records — all ``type: image`` dicts
        extra_dataset_lines — count of dataset lines after the first
        unknown_types — Counter of other ``type`` values
        parse_errors — list of (line_number, error_msg) for bad JSON
    """
    dataset_record: dict[str, Any] | None = None
    image_records: list[dict[str, Any]] = []
    extra_dataset_lines = 0
    unknown_types: Counter[str] = Counter()
    parse_errors: list[tuple[int, str]] = []

    for line_number, record, error_msg in records:
        if error_msg is not None:
            parse_errors.append((line_number, error_msg))
            continue
        assert record is not None
        record_type = record.get("type")
        if record_type == "dataset":
            if dataset_record is None:
                dataset_record = record
            else:
                extra_dataset_lines += 1
        elif record_type == "image":
            image_records.append(record)
        else:
            label = str(record_type) if record_type is not None else "<missing type>"
            unknown_types[label] += 1

    return dataset_record, image_records, extra_dataset_lines, unknown_types, parse_errors


def extract_boxes(image_record: dict[str, Any]) -> list[int]:
    """
    Return class IDs from ``annotations.boxes`` for one image record.

    Each box is ``[class_id, x_center, y_center, width, height]`` (normalized).
    Missing or malformed ``annotations`` yields an empty list.
    """
    annotations = image_record.get("annotations")
    if not isinstance(annotations, dict):
        return []
    boxes = annotations.get("boxes")
    if not isinstance(boxes, list):
        return []
    class_ids: list[int] = []
    for box in boxes:
        if isinstance(box, (list, tuple)) and len(box) >= 1:
            try:
                class_ids.append(int(box[0]))
            except (TypeError, ValueError):
                continue
    return class_ids


def audit(
    dataset_record: dict[str, Any] | None,
    image_records: list[dict[str, Any]],
    parse_errors: list[tuple[int, str]],
    extra_dataset_lines: int = 0,
    unknown_types: Counter[str] | None = None,
) -> AuditResult:
    """Build an :class:`AuditResult` from the dataset header and image rows."""
    result = AuditResult()
    result.parse_error_count = len(parse_errors)
    result.parse_error_samples = parse_errors[:PARSE_ERROR_SAMPLE_LIMIT]
    result.extra_dataset_lines = extra_dataset_lines
    if unknown_types:
        result.unknown_types = unknown_types

    if dataset_record:
        result.dataset_name = dataset_record.get("name")
        raw_names = dataset_record.get("class_names")
        if isinstance(raw_names, dict):
            result.class_names = {str(k): str(v) for k, v in raw_names.items()}

    split_counts: Counter[str] = Counter()
    class_counts: Counter[int] = Counter()
    widths: list[int] = []
    heights: list[int] = []

    for image in image_records:
        result.total_images += 1

        split = image.get("split")
        split_key = str(split) if split is not None else "<missing split>"
        split_counts[split_key] += 1

        if "url" not in image:
            result.missing_url += 1
        elif not str(image.get("url", "")).strip():
            result.empty_url += 1

        w, h = image.get("width"), image.get("height")
        if isinstance(w, int) and isinstance(h, int):
            widths.append(w)
            heights.append(h)

        boxes = extract_boxes(image)
        if not boxes and not isinstance(image.get("annotations"), dict):
            result.no_annotations += 1
        elif isinstance(image.get("annotations"), dict) and not boxes:
            # annotations dict present but no usable boxes
            boxes_field = image["annotations"].get("boxes")
            if boxes_field is None or (
                isinstance(boxes_field, list) and len(boxes_field) == 0
            ):
                result.no_annotations += 1

        for class_id in boxes:
            class_counts[class_id] += 1

    result.split_counts = dict(split_counts)
    result.class_counts = dict(class_counts)

    if widths:
        result.width_min = min(widths)
        result.width_max = max(widths)
        result.width_median = float(statistics.median(widths))
    if heights:
        result.height_min = min(heights)
        result.height_max = max(heights)
        result.height_median = float(statistics.median(heights))

    return result


def format_report(audit_result: AuditResult) -> str:
    """Turn an :class:`AuditResult` into a human-readable text report."""
    lines: list[str] = []
    lines.append("=" * 60)
    lines.append("Construction PPE NDJSON — dataset audit")
    lines.append("=" * 60)
    if audit_result.dataset_name:
        lines.append(f"Dataset name: {audit_result.dataset_name}")
    lines.append("")
    lines.append(f"Total image records: {audit_result.total_images}")
    lines.append("")
    lines.append("Images by split:")
    for split_name in sorted(audit_result.split_counts.keys()):
        lines.append(f"  {split_name}: {audit_result.split_counts[split_name]}")
    lines.append("")
    lines.append("Image dimensions (pixels):")
    if audit_result.width_min is not None:
        lines.append(
            f"  width  — min: {audit_result.width_min}, "
            f"max: {audit_result.width_max}, median: {audit_result.width_median:.1f}"
        )
        lines.append(
            f"  height — min: {audit_result.height_min}, "
            f"max: {audit_result.height_max}, median: {audit_result.height_median:.1f}"
        )
    else:
        lines.append("  (no valid width/height found)")
    lines.append("")
    lines.append("Class names (from dataset metadata):")
    if audit_result.class_names:
        for key in sorted(audit_result.class_names.keys(), key=lambda x: int(x)):
            cid = int(key)
            count = audit_result.class_counts.get(cid, 0)
            lines.append(
                f"  {cid}: {audit_result.class_names[key]} — {count} boxes"
            )
    else:
        lines.append("  (no class_names on dataset record)")
    lines.append("")
    lines.append("Issue counts:")
    lines.append(f"  missing url field: {audit_result.missing_url}")
    lines.append(f"  empty url:         {audit_result.empty_url}")
    lines.append(f"  no annotations:    {audit_result.no_annotations}")
    lines.append(f"  malformed JSON lines: {audit_result.parse_error_count}")
    if audit_result.parse_error_samples:
        lines.append("  sample parse errors (line → message):")
        for line_no, msg in audit_result.parse_error_samples:
            lines.append(f"    {line_no}: {msg}")
    if audit_result.extra_dataset_lines:
        lines.append(
            f"  extra dataset header lines (after first): "
            f"{audit_result.extra_dataset_lines}"
        )
    if audit_result.unknown_types:
        lines.append("  unknown record types:")
        for typ, count in audit_result.unknown_types.items():
            lines.append(f"    {typ}: {count}")
    lines.append("")
    total_boxes = sum(audit_result.class_counts.values())
    lines.append(f"Total boxes (all classes): {total_boxes}")
    lines.append("=" * 60)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Audit Ultralytics NDJSON dataset metadata and labels."
    )
    parser.add_argument(
        "--ndjson",
        type=Path,
        default=DEFAULT_NDJSON,
        help=f"Path to .ndjson file (default: {DEFAULT_NDJSON})",
    )
    args = parser.parse_args(argv)
    ndjson_path: Path = args.ndjson

    if not ndjson_path.is_file():
        print(f"Error: file not found: {ndjson_path}", file=sys.stderr)
        return 1

    records = read_ndjson_lines(ndjson_path)
    (
        dataset_record,
        image_records,
        extra_dataset_lines,
        unknown_types,
        parse_errors,
    ) = partition_records(records)
    audit_result = audit(
        dataset_record,
        image_records,
        parse_errors,
        extra_dataset_lines=extra_dataset_lines,
        unknown_types=unknown_types,
    )
    print(format_report(audit_result))
    return 0


if __name__ == "__main__":
    sys.exit(main())