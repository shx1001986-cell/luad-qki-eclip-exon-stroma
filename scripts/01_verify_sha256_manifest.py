#!/usr/bin/env python3
"""
Verify repository file integrity against SHA256SUMS.txt.

Cross-platform (Linux / macOS / Windows). Uses pathlib relative paths rooted at
REPO_ROOT = Path(__file__).resolve().parents[1].

Manifest line format:
    <64-hex-sha256>  <unix-relative-path>

Exits with status 0 iff every listed file exists and matches its SHA-256 digest;
exits with status 1 on any missing file, malformed entry, or digest mismatch.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(manifest_path: Path, repo_root: Path) -> int:
    if not manifest_path.is_file():
        print(f"[ERROR] Manifest not found: {manifest_path}", file=sys.stderr)
        return 1

    lines = manifest_path.read_text(encoding="utf-8").splitlines()
    entries: list[tuple[str, str]] = []
    malformed: list[str] = []

    for lineno, raw in enumerate(lines, start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = raw.split("  ", 1)
        if len(parts) != 2 or not HEX64_RE.match(parts[0]):
            malformed.append(f"line {lineno}: {raw}")
            continue
        entries.append((parts[0].lower(), parts[1].strip()))

    if not entries and not malformed:
        print("[ERROR] SHA256SUMS.txt contains no checksum entries.", file=sys.stderr)
        return 1

    passed = 0
    mismatches: list[str] = []
    missing: list[str] = []

    for expected, rel_unix in entries:
        target = repo_root / Path(*rel_unix.split("/"))
        if not target.is_file():
            missing.append(rel_unix)
            continue
        actual = sha256_file(target)
        if actual == expected:
            passed += 1
        else:
            mismatches.append(f"{rel_unix} (expected {expected[:12]}..., got {actual[:12]}...)")

    total = len(entries)
    print(f"SHA-256 manifest verification: {manifest_path.name}")
    print(f"Total checked: {total}")
    print(f"Passed:        {passed}")
    print(f"Missing:       {len(missing)}")
    print(f"Mismatched:    {len(mismatches)}")
    print(f"Malformed:     {len(malformed)}")

    if malformed:
        print("\nMalformed lines:")
        for m in malformed:
            print(f"  - {m}")
    if missing:
        print("\nMissing files:")
        for m in missing:
            print(f"  - {m}")
    if mismatches:
        print("\nDigest mismatches:")
        for m in mismatches:
            print(f"  - {m}")

    if malformed or missing or mismatches:
        print("\nSTATUS: FAIL")
        return 1

    print("\nSTATUS: OK (100% matched, 0 mismatches)")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify SHA256SUMS.txt manifest.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=REPO_ROOT / "SHA256SUMS.txt",
        help="Path to SHA256SUMS.txt (default: <repo>/SHA256SUMS.txt)",
    )
    args = parser.parse_args()
    return verify_manifest(args.manifest.resolve(), REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())
