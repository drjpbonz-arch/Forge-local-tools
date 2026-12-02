#!/usr/bin/env python3
"""
run_all.py - run every known-answer test in this folder.

Usage:  python run_all.py [--json-dir DIR] [--verbose]
Exit 0 only if every case in every suite passed; 1 otherwise; 2 on a harness error.
Each suite can also be run alone, against any copy of its tool:
  python test_blinding_harness.py  --tool PATH
  python test_sanitize_manifest.py --tool PATH
"""
import argparse, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
SUITES = ["test_blinding_harness.py", "test_sanitize_manifest.py"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json-dir", help="write one <suite>.json result file per suite here")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    worst = 0
    for s in SUITES:
        argv = [sys.executable, "-I", os.path.join(HERE, s)]
        if a.json_dir:
            os.makedirs(a.json_dir, exist_ok=True)
            argv += ["--json", os.path.join(a.json_dir, s.replace(".py", ".json"))]
        if a.verbose:
            argv.append("--verbose")
        rc = subprocess.call(argv)
        worst = max(worst, rc)
    print("\nALL SUITES PASSED" if worst == 0 else f"\nAT LEAST ONE SUITE FAILED (worst exit code {worst})")
    sys.exit(worst)


if __name__ == "__main__":
    main()
