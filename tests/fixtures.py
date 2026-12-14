"""Fetch the public, immutable export fixtures and validate every file."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

PUBLIC_BASE = (
    "https://pub-b634586b6a4b40f8a7157b208dffd5f7.r2.dev/"
    "flexneuart-data/test-data/neural-ranker-huggingface-export-fixtures/v1/"
)
MANIFEST_SHA256 = "1b30e3a27b9c0dd02804fa9f199d85ca72afc1abf879441ce1612451e11e6ce6"


def _sha256(data):
    return hashlib.sha256(data).hexdigest()


def _download(relative):
    return subprocess.check_output([
        "curl", "--fail", "--silent", "--show-error", "--location", "--max-time", "30",
        "--retry", "3", PUBLIC_BASE + quote(relative),
    ])


def _read(root, relative, expected, *, local_only):
    file = root / relative
    if file.is_file():
        data = file.read_bytes()
        if _sha256(data) == expected:
            return data
    if local_only:
        raise ValueError(f"Missing or invalid fixture {file}")
    data = _download(relative)
    if _sha256(data) != expected:
        raise ValueError(f"Public fixture checksum mismatch: {relative}")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return data


def load_fixtures():
    local = os.environ.get("FLEXNEUCORE_FIXTURES")
    cache = os.environ.get("FLEXNEUCORE_FIXTURE_CACHE")
    default = Path.home() / ".cache" / "flexneucore" / "fixtures-v1"
    root = Path(local or cache or default)
    manifest = _read(root, "manifest.json", MANIFEST_SHA256, local_only=bool(local))
    files = json.loads(manifest)
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda item: _read(root, *item, local_only=bool(local)), files.items()))
    return root
