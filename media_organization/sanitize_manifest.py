"""
sanitize_manifest.py — Copy only media rows (video/photo/audio) from a local,
non-synced manifest into a shared manifests folder. Document/project rows
(patents, filings, etc.) stay in the local manifest only and never sync.

Revision 2026-12-01 (on top of the 31 OCT fix: atomic write, media_type column check,
self-overwrite guard):
  * --out-dir DIR (the default is still ../01_inventory/manifests beside this script);
  * media_type is matched without regard to letter case or surrounding spaces;
  * in every kept row, the user name inside a home-folder path is replaced with
    <user>: C:\\Users\\<name>\\..., \\\\server\\home\\<name>\\..., /Users/<name>/...,
    /home/<name>/... (--keep-user-paths turns this off);
  * an unreadable source (not UTF-8, ragged rows) stops the run with nothing written.
Known-answer tests: tests/test_sanitize_manifest.py.
It does NOT scrub any other text in kept rows: a person's name inside a file name
or a notes column passes through unchanged. Review those columns yourself.

Usage:
    python sanitize_manifest.py SOURCE.csv [--out-dir DIR] [--keep-user-paths]
"""

import argparse
import csv
import os
import re
import sys
import tempfile
from pathlib import Path

# Row types allowed to sync into the shared/cloud project; everything else stays local.
KEEP = {"video", "photo", "audio"}
DEFAULT_OUT_DIR = Path(__file__).resolve().parent.parent / "01_inventory" / "manifests"
USER_PATHS = [
    re.compile(r"(?i)\b([A-Z]:[\\/]+(?:Users|Documents and Settings)[\\/]+)(?!<user>)[^\\/\"',;|]+"),
    re.compile(r"(?i)(\\\\[^\\]+\\(?:home|homes|users)\$?\\)(?!<user>)[^\\/\"',;|]+"),
    re.compile(r"((?<![\w.])/(?:home|Users)/)(?!<user>)[^/\"',;|]+"),
]


def scrub_user_paths(value):
    n = 0
    for rx in USER_PATHS:
        value, k = rx.subn(r"\1<user>", value)
        n += k
    return value, n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Copy only media rows of a manifest to a shared folder.")
    ap.add_argument("source")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--keep-user-paths", action="store_true",
                    help="do not replace the user name inside home-folder paths")
    a = ap.parse_args(argv)

    # --- Validate the source and the destination before anything is written -- #
    src = Path(a.source).resolve()  # resolve: a relative path or symlink must not dodge the checks below
    out_dir = a.out_dir.resolve()
    if not src.is_file():
        sys.exit(f"Not found: {src}")
    if not out_dir.is_dir():
        sys.exit(f"Output folder does not exist: {out_dir}")
    # Refuse to run on a manifest that already lives in the output folder (nothing to strip).
    if out_dir in src.parents:
        sys.exit("Source manifest is already inside the output folder — nothing to sanitize.")
    out = out_dir / src.name
    if out.exists() and os.path.samefile(out, src):
        sys.exit("Output would overwrite the source manifest — refusing.")

    # --- Copy through only the media rows; count what's kept vs. held back --- #
    kept = skipped = scrubbed = 0
    try:
        with open(src, newline="", encoding="utf-8") as f_in:
            reader = csv.DictReader(f_in)
            if not reader.fieldnames or "media_type" not in reader.fieldnames:
                sys.exit("Source has no 'media_type' column — nothing written.")
            # Write to a temporary file beside the output and move it into place only when
            # complete, so a crash or a bad source never leaves a truncated manifest behind.
            fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=".sanitize_", suffix=".csv")
            try:
                with os.fdopen(fd, "w", newline="", encoding="utf-8") as f_out:
                    writer = csv.DictWriter(f_out, fieldnames=reader.fieldnames)
                    writer.writeheader()
                    for row in reader:
                        if None in row:
                            raise ValueError(f"line {reader.line_num} has more fields than the header")
                        if (row.get("media_type") or "").strip().lower() in KEEP:
                            if not a.keep_user_paths:
                                for k, v in row.items():
                                    if isinstance(v, str):
                                        row[k], n = scrub_user_paths(v)
                                        scrubbed += n
                            writer.writerow(row)
                            kept += 1
                        else:
                            skipped += 1  # document/project rows: left in the local manifest only
                os.replace(tmp, out)
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
    except UnicodeDecodeError as e:
        sys.exit(f"Source is not UTF-8 text ({e.reason} at byte {e.start}) — nothing written.")
    except (csv.Error, ValueError) as e:
        sys.exit(f"Source is not a well-formed CSV ({e}) — nothing written.")
    print(f"Media rows copied: {kept}")
    print(f"Document/other rows kept local-only: {skipped}")
    print(f"User names replaced in paths: {scrubbed}")
    print(f"Sanitized manifest: {out}")
    print("Next: merge the sanitized manifest into your catalog.")


if __name__ == "__main__":
    main()
