#!/usr/bin/env python3
"""
Download a small sample of Construction PPE images from the local NDJSON manifest.

Selects 10 training and 10 validation images, saves them under
``dataset/images/sample/{train,val}/``, and writes a JSON manifest alongside them.
Does not touch the NDJSON file or download the full dataset.

Run from the project root::

    source .venv/bin/activate && python training/download_sample.py
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any, Callable

import requests
from PIL import Image
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Allow ``python training/download_sample.py`` without installing the repo.
_TRAINING_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _TRAINING_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import inspect_dataset  # noqa: E402

DEFAULT_NDJSON = inspect_dataset.DEFAULT_NDJSON
partition_records = inspect_dataset.partition_records
read_ndjson_lines = inspect_dataset.read_ndjson_lines

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
SAMPLE_ROOT = PROJECT_ROOT / "dataset" / "images" / "sample"
MANIFEST_PATH = SAMPLE_ROOT / "manifest.json"
TRAIN_DIR = SAMPLE_ROOT / "train"
VAL_DIR = SAMPLE_ROOT / "val"

TRAIN_COUNT = 10
VAL_COUNT = 10

REQUEST_TIMEOUT = (10, 60)  # (connect seconds, read seconds)
MAX_DOWNLOAD_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 1.0


@dataclass
class ImageManifestEntry:
    filename: str
    split: str
    url: str
    ndjson_width: int | None
    ndjson_height: int | None
    status: str
    file_size_bytes: int | None = None
    verified_width: int | None = None
    verified_height: int | None = None
    error: str | None = None


@dataclass
class DownloadReport:
    entries: list[ImageManifestEntry] = field(default_factory=list)

    @property
    def ok_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "ok")

    @property
    def skipped_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "skipped_exists")

    @property
    def failed_count(self) -> int:
        return sum(1 for e in self.entries if e.status == "failed")


def select_sample_records(
    image_records: list[dict[str, Any]],
    train_count: int = TRAIN_COUNT,
    val_count: int = VAL_COUNT,
) -> list[dict[str, Any]]:
    """
    Pick the first ``train_count`` train images and ``val_count`` val images.

    Order follows the NDJSON file so runs are reproducible.
    """
    train_rows = [r for r in image_records if r.get("split") == "train"]
    val_rows = [r for r in image_records if r.get("split") == "val"]
    if len(train_rows) < train_count:
        raise ValueError(
            f"Need {train_count} train images, found {len(train_rows)} in NDJSON"
        )
    if len(val_rows) < val_count:
        raise ValueError(
            f"Need {val_count} val images, found {len(val_rows)} in NDJSON"
        )
    return train_rows[:train_count] + val_rows[:val_count]


def destination_for_record(record: dict[str, Any], sample_root: Path = SAMPLE_ROOT) -> Path:
    """Map an image record to its on-disk path under sample/train or sample/val."""
    split = record.get("split")
    if split not in ("train", "val"):
        raise ValueError(f"Unsupported split for sample download: {split!r}")
    filename = record.get("file")
    if not filename or not str(filename).strip():
        raise ValueError("Image record is missing a non-empty 'file' field")
    return sample_root / str(split) / Path(str(filename)).name


def validate_image_bytes(data: bytes) -> tuple[bool, int | None, int | None, str | None]:
    """
    Confirm ``data`` is a readable image via Pillow.

    Returns ``(ok, width, height, error_message)``.
    """
    if not data:
        return False, None, None, "empty response body"
    try:
        with Image.open(BytesIO(data)) as img:
            img.verify()
        with Image.open(BytesIO(data)) as img:
            width, height = img.size
        return True, width, height, None
    except Exception as exc:
        return False, None, None, str(exc)


def build_requests_session() -> requests.Session:
    """Session with limited automatic retries on transient HTTP failures."""
    session = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def download_url_bytes(
    url: str,
    session: requests.Session,
    timeout: tuple[float, float] = REQUEST_TIMEOUT,
    max_attempts: int = MAX_DOWNLOAD_ATTEMPTS,
    backoff_seconds: float = RETRY_BACKOFF_SECONDS,
) -> tuple[bytes | None, str | None]:
    """
    GET ``url`` with manual retries (in addition to adapter retries).

    Returns ``(body, error)`` where exactly one of them is set on failure/success.
    """
    last_error: str | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            response = session.get(url, timeout=timeout)
            response.raise_for_status()
            return response.content, None
        except requests.RequestException as exc:
            last_error = str(exc)
            if attempt < max_attempts:
                import time

                time.sleep(backoff_seconds * attempt)
    return None, last_error


def process_one_image(
    record: dict[str, Any],
    session: requests.Session,
    sample_root: Path = SAMPLE_ROOT,
    download_fn: Callable[..., tuple[bytes | None, str | None]] | None = None,
) -> ImageManifestEntry:
    """Download (or skip) one image and build a manifest entry."""
    url = str(record.get("url") or "").strip()
    split = str(record.get("split"))
    filename = Path(str(record.get("file"))).name
    ndjson_w = record.get("width")
    ndjson_h = record.get("height")
    ndjson_width = ndjson_w if isinstance(ndjson_w, int) else None
    ndjson_height = ndjson_h if isinstance(ndjson_h, int) else None

    dest = destination_for_record(record, sample_root)

    if not url:
        return ImageManifestEntry(
            filename=filename,
            split=split,
            url=url,
            ndjson_width=ndjson_width,
            ndjson_height=ndjson_height,
            status="failed",
            error="missing or empty url",
        )

    if dest.is_file():
        size = dest.stat().st_size
        with dest.open("rb") as handle:
            ok, vw, vh, err = validate_image_bytes(handle.read())
        return ImageManifestEntry(
            filename=filename,
            split=split,
            url=url,
            ndjson_width=ndjson_width,
            ndjson_height=ndjson_height,
            status="skipped_exists" if ok else "failed",
            file_size_bytes=size,
            verified_width=vw,
            verified_height=vh,
            error=None if ok else err or "existing file is not a valid image",
        )

    fetch = download_fn or download_url_bytes
    body, fetch_error = fetch(url, session)
    if fetch_error is not None or body is None:
        return ImageManifestEntry(
            filename=filename,
            split=split,
            url=url,
            ndjson_width=ndjson_width,
            ndjson_height=ndjson_height,
            status="failed",
            error=fetch_error or "download returned no data",
        )

    ok, vw, vh, verr = validate_image_bytes(body)
    if not ok:
        return ImageManifestEntry(
            filename=filename,
            split=split,
            url=url,
            ndjson_width=ndjson_width,
            ndjson_height=ndjson_height,
            status="failed",
            error=verr,
        )

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(body)
    return ImageManifestEntry(
        filename=filename,
        split=split,
        url=url,
        ndjson_width=ndjson_width,
        ndjson_height=ndjson_height,
        status="ok",
        file_size_bytes=len(body),
        verified_width=vw,
        verified_height=vh,
    )


def run_download(
    ndjson_path: Path,
    sample_root: Path = SAMPLE_ROOT,
    train_count: int = TRAIN_COUNT,
    val_count: int = VAL_COUNT,
    session: requests.Session | None = None,
) -> DownloadReport:
    """Load NDJSON, select samples, download, return structured report."""
    records = read_ndjson_lines(ndjson_path)
    _dataset, image_records, *_rest = partition_records(records)
    selected = select_sample_records(image_records, train_count, val_count)

    owns_session = session is None
    if session is None:
        session = build_requests_session()
    report = DownloadReport()
    try:
        for record in selected:
            report.entries.append(process_one_image(record, session, sample_root))
    finally:
        if owns_session:
            session.close()
    return report


def save_manifest(
    report: DownloadReport,
    ndjson_path: Path,
    manifest_path: Path = MANIFEST_PATH,
) -> None:
    """Write manifest JSON (lives under gitignored ``dataset/``)."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "ndjson": str(ndjson_path.resolve()),
        "summary": {
            "ok": report.ok_count,
            "skipped_exists": report.skipped_count,
            "failed": report.failed_count,
            "total": len(report.entries),
        },
        "images": [asdict(entry) for entry in report.entries],
    }
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def format_console_report(report: DownloadReport) -> str:
    """Human-readable summary for stdout."""
    lines = [
        "=" * 60,
        "Sample image download report",
        "=" * 60,
        f"Total selected: {len(report.entries)}",
        f"  downloaded ok:     {report.ok_count}",
        f"  skipped (exists):  {report.skipped_count}",
        f"  failed:            {report.failed_count}",
        "",
    ]
    for entry in report.entries:
        size = (
            f"{entry.file_size_bytes} bytes"
            if entry.file_size_bytes is not None
            else "n/a"
        )
        dims = (
            f"{entry.verified_width}x{entry.verified_height}"
            if entry.verified_width and entry.verified_height
            else "n/a"
        )
        line = (
            f"[{entry.status}] {entry.split}/{entry.filename} — "
            f"size={size}, dims={dims}"
        )
        if entry.error:
            line += f" — error: {entry.error}"
        lines.append(line)
    lines.append("")
    lines.append(f"Manifest: {MANIFEST_PATH}")
    lines.append("=" * 60)
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Download a 20-image sample from Construction PPE NDJSON URLs."
    )
    parser.add_argument(
        "--ndjson",
        type=Path,
        default=DEFAULT_NDJSON,
        help=f"Path to NDJSON (default: {DEFAULT_NDJSON})",
    )
    parser.add_argument(
        "--train-count",
        type=int,
        default=TRAIN_COUNT,
        help=f"Training images to download (default: {TRAIN_COUNT})",
    )
    parser.add_argument(
        "--val-count",
        type=int,
        default=VAL_COUNT,
        help=f"Validation images to download (default: {VAL_COUNT})",
    )
    args = parser.parse_args(argv)

    if not args.ndjson.is_file():
        print(f"Error: NDJSON not found: {args.ndjson}", file=sys.stderr)
        return 1

    try:
        report = run_download(
            args.ndjson,
            train_count=args.train_count,
            val_count=args.val_count,
        )
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    save_manifest(report, args.ndjson)
    print(format_console_report(report))
    return 1 if report.failed_count else 0


if __name__ == "__main__":
    sys.exit(main())