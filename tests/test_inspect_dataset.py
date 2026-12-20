"""Tests for training.inspect_dataset (small inline fixtures only)."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

# Allow importing from training/ without installing a package.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.inspect_dataset import (  # noqa: E402
    audit,
    extract_boxes,
    format_report,
    partition_records,
    read_ndjson_lines,
)


def _lines_from_strings(*rows: str):
    """Yield the same tuples as read_ndjson_lines for inline JSON strings."""
    for i, row in enumerate(rows, start=1):
        try:
            yield i, json.loads(row), None
        except json.JSONDecodeError as exc:
            yield i, None, str(exc)


class TestExtractBoxes(unittest.TestCase):
    def test_boxes_present(self):
        rec = {
            "type": "image",
            "annotations": {"boxes": [[0, 0.5, 0.5, 0.1, 0.1], [2, 0.2, 0.3, 0.1, 0.1]]},
        }
        self.assertEqual(extract_boxes(rec), [0, 2])

    def test_missing_annotations(self):
        self.assertEqual(extract_boxes({"type": "image"}), [])
        self.assertEqual(extract_boxes({"annotations": "bad"}), [])


class TestPartitionRecords(unittest.TestCase):
    def test_split_dataset_and_images(self):
        ndjson = [
            '{"type":"dataset","name":"Test","class_names":{"0":"a"}}',
            '{"type":"image","split":"train","url":"http://x"}',
            '{"type":"image","split":"val","url":"http://y"}',
            "not json",
        ]
        records = list(_lines_from_strings(*ndjson))
        ds, images, extra, unknown, errors = partition_records(iter(records))
        self.assertEqual(ds["name"], "Test")
        self.assertEqual(len(images), 2)
        self.assertEqual(extra, 0)
        self.assertEqual(len(errors), 1)


class TestFormatReport(unittest.TestCase):
    def test_snippet_contains_totals(self):
        ds = {"type": "dataset", "name": "Demo", "class_names": {"0": "hat"}}
        images = [
            {
                "type": "image",
                "split": "train",
                "url": "u",
                "width": 100,
                "height": 200,
                "annotations": {"boxes": [[0, 0.5, 0.5, 0.1, 0.1]]},
            }
        ]
        result = audit(ds, images, [])
        text = format_report(result)
        self.assertIn("Total image records: 1", text)
        self.assertIn("train: 1", text)
        self.assertIn("Total boxes (all classes): 1", text)


if __name__ == "__main__":
    unittest.main()