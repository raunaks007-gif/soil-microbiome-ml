"""Regression guard: verifies that no frozen artifact has been modified.

Recomputes SHA-256 of every file listed in FROZEN_MANIFEST.json and asserts
it matches the stored hash. Runs at the end of every phase and in the final check.
If it fails: STOP, restore the file from _frozen_v1/, log what happened.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = PROJECT_ROOT / "FROZEN_MANIFEST.json"
FROZEN_DIR = PROJECT_ROOT / "_frozen_v1"


def _load_manifest() -> dict[str, str]:
    if not MANIFEST_PATH.exists():
        pytest.fail(f"FROZEN_MANIFEST.json not found at {MANIFEST_PATH}")
    with open(MANIFEST_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _manifest_entries() -> list[tuple[str, str, Path | None]]:
    """Return list of (key, expected_hash, actual_path_or_None)."""
    manifest = _load_manifest()
    entries = []
    for key, expected_hash in manifest.items():
        if key in ("manifest_created", "manifest_version"):
            continue
        if key.startswith("original/"):
            rel = key[len("original/"):]
            actual = PROJECT_ROOT / rel
        else:
            actual = FROZEN_DIR / key
        entries.append((key, expected_hash, actual if actual.exists() else None))
    return entries


@pytest.mark.parametrize("key,expected_hash,actual_path", _manifest_entries())
def test_frozen_artifact_hash(key: str, expected_hash: str, actual_path: Path | None) -> None:
    """Each frozen file's SHA-256 must equal the manifest value."""
    if actual_path is None or not actual_path.is_file():
        pytest.fail(f"Frozen artifact missing: {key} (expected at {actual_path})")
    actual_hash = _sha256(actual_path)
    assert actual_hash == expected_hash, (
        f"HASH MISMATCH for {key}:\n"
        f"  expected: {expected_hash}\n"
        f"  actual:   {actual_hash}\n"
        f"  Restore from _frozen_v1/{key} if this was unintended."
    )
