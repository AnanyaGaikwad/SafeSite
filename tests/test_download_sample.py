"""Tests for training.download_sample (selection + validation; no real downloads)."""

from __future__ import annotations

import io
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from training.download_sample import (  # noqa: E402
    destination_for_record,
    process_one_image,
    select_sample_records,
    validate_image_bytes,
)


def _tiny_png() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 2), color=(10, 20, 30)).save(buf, format="PNG")
    return buf.getvalue()


class TestSelectSampleRecords(unittest.TestCase):
    def test_takes_first_n_per_split(self):
        rows = (
            [{"type": "image", "split": "train", "file": f"t{i}.jpg"} for i in range(12)]
            + [{"type": "image", "split": "val", "file": f"v{i}.jpg"} for i in range(12)]
        )
        picked = select_sample_records(rows, train_count=10, val_count=10)
        self.assertEqual(len(picked), 20)
        self.assertTrue(all(r["file"].startswith("t") for r in picked[:10]))
        self.assertTrue(all(r["file"].startswith("v") for r in picked[10:]))

    def test_raises_when_insufficient_train(self):
        rows = [{"type": "image", "split": "train", "file": "a.jpg"}]
        with self.assertRaises(ValueError):
            select_sample_records(rows, train_count=10, val_count=0)


class TestValidateImageBytes(unittest.TestCase):
    def test_accepts_png(self):
        data = _tiny_png()
        ok, w, h, err = validate_image_bytes(data)
        self.assertTrue(ok)
        self.assertEqual((w, h), (4, 2))
        self.assertIsNone(err)

    def test_rejects_garbage(self):
        ok, w, h, err = validate_image_bytes(b"not-an-image")
        self.assertFalse(ok)
        self.assertIsNone(w)
        self.assertIsNotNone(err)


class TestDestinationAndProcess(unittest.TestCase):
    def test_destination_paths(self):
        rec = {
            "split": "val",
            "file": "nested/name.jpg",
            "url": "https://example.com/x.jpg",
        }
        dest = destination_for_record(rec, Path("/tmp/sample"))
        self.assertEqual(dest, Path("/tmp/sample/val/name.jpg"))

    def test_skips_existing_file(self):
        png = _tiny_png()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = {
                "split": "train",
                "file": "keep.jpg",
                "url": "https://example.com/keep.jpg",
                "width": 4,
                "height": 2,
            }
            dest = root / "train" / "keep.jpg"
            dest.parent.mkdir(parents=True)
            dest.write_bytes(png)

            calls = {"n": 0}

            def fake_download(_url, _session):
                calls["n"] += 1
                return png, None

            entry = process_one_image(
                rec,
                session=object(),  # unused
                sample_root=root,
                download_fn=fake_download,
            )
            self.assertEqual(entry.status, "skipped_exists")
            self.assertEqual(calls["n"], 0)
            self.assertEqual(entry.verified_width, 4)


if __name__ == "__main__":
    unittest.main()