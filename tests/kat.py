#!/usr/bin/env python3
"""
kat.py - a known-answer test kit for de-identification tools. Standard library only.

Each test_<tool>.py builds SYNTHETIC records at run time inside a temporary folder
(deleted afterwards unless --keep), plants identifiers whose values are known in
advance, runs the tool under test as a separate process, and records one result
per case in six categories:

  recall       every planted identifier is gone from the output
  precision    every planted non-identifier (clinical terms, numbers, code) survives
  consistency  one input value -> one replacement, within a run and across runs
  immutable    the input files are byte-identical, with the same mtime, afterwards
  failsafe     malformed input -> non-zero exit and no partial or clobbered output
  unusual      identifiers in unusual formats; a miss is reported, never skipped

Rules the kit enforces:
  * nothing is skipped: if the tool crashed or wrote no output, every case that
    needed that output FAILS ("a tool that reports nothing passes nothing"); the
    "input unchanged" cases also count only when the run wrote output;
  * a run with zero cases is a failure;
  * exit code 0 only when every case passed; 1 when any case failed; 2 when the
    harness itself could not run (for example, the tool file is missing).

Every synthetic value is invented: person and place names are made up, phone
numbers use the 555-01xx range set aside for fiction, e-mail addresses use the
example.com / example.org documentation domains, SSN-shaped strings use the
900-999 area range that is never issued. No file of synthetic data is shipped;
the generators below write them fresh on every run, with SYNTHETIC in each name.
"""
import argparse, contextlib, hashlib, json, os, shutil, struct, subprocess, sys, tempfile, zlib

CATEGORIES = ("recall", "precision", "consistency", "immutable", "failsafe", "unusual")


# ---------------------------------------------------------------------- results
class Results:
    def __init__(self, suite, tool_path):
        self.suite = suite
        self.tool = os.path.basename(tool_path)
        self.tool_sha256 = sha256_file(tool_path) if os.path.isfile(tool_path) else None
        self.cases = []

    def check(self, case_id, category, passed, detail=""):
        assert category in CATEGORIES, category
        self.cases.append({"id": case_id, "category": category, "passed": bool(passed), "detail": detail})
        return bool(passed)

    def check_absent(self, case_id, category, haystack, needle, what, case_sensitive=True):
        """Recall helper. haystack None means the tool produced no output: FAIL."""
        if haystack is None:
            return self.check(case_id, category, False, f"{what}: no output to inspect")
        h, n = (haystack, needle) if case_sensitive else (haystack.lower(), needle.lower())
        found = n in h
        return self.check(case_id, category, not found, f"{what}: " + ("STILL PRESENT" if found else "removed"))

    def check_present(self, case_id, category, haystack, needle, what):
        """Precision helper."""
        if haystack is None:
            return self.check(case_id, category, False, f"{what}: no output to inspect")
        ok = needle in haystack
        return self.check(case_id, category, ok, f"{what}: " + ("survived" if ok else "LOST OR ALTERED"))

    def summary(self):
        by = {c: [0, 0] for c in CATEGORIES}
        for c in self.cases:
            by[c["category"]][1] += 1
            by[c["category"]][0] += c["passed"]
        passed = sum(c["passed"] for c in self.cases)
        return {"suite": self.suite, "tool": self.tool, "tool_sha256": self.tool_sha256,
                "passed": passed, "total": len(self.cases),
                "by_category": {k: f"{v[0]}/{v[1]}" for k, v in by.items() if v[1]},
                "failed": [c for c in self.cases if not c["passed"]]}

    def report(self, json_path=None, verbose=False):
        s = self.summary()
        print(f"\n== {s['suite']}  tool={s['tool']}  sha256={str(s['tool_sha256'])[:16]}...")
        for c in self.cases:
            if verbose or not c["passed"]:
                print(f"  [{'PASS' if c['passed'] else 'FAIL'}] {c['category']:<11} {c['id']:<6} {c['detail']}")
        print(f"  by category: {s['by_category']}")
        print(f"  RESULT: {s['passed']}/{s['total']} cases passed")
        if json_path:
            with open(json_path, "w", encoding="utf-8") as fh:
                json.dump({**s, "cases": self.cases}, fh, indent=1)
        return 0 if (s["total"] and s["passed"] == s["total"]) else 1


# ---------------------------------------------------------------------- running
def common_args(description, default_tool):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("--tool", default=default_tool, help="path of the tool under test")
    ap.add_argument("--json", help="write the case results to this JSON file")
    ap.add_argument("--keep", action="store_true", help="keep the temporary synthetic folder")
    ap.add_argument("--verbose", action="store_true", help="print passing cases too")
    a = ap.parse_args()
    if not os.path.isfile(a.tool):
        print(f"harness error: tool not found: {a.tool}", file=sys.stderr)
        sys.exit(2)
    a.tool = os.path.abspath(a.tool)
    return a


def run_tool(argv, cwd=None, timeout=120):
    """Run `python -I <argv...>`; never raises for a non-zero exit."""
    try:
        return subprocess.run([sys.executable, "-I", *argv], cwd=cwd, capture_output=True,
                              text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        return subprocess.CompletedProcess(e.cmd, 124, "", "TIMEOUT")


@contextlib.contextmanager
def workdir(keep=False, prefix="kat_SYNTHETIC_"):
    d = tempfile.mkdtemp(prefix=prefix)
    try:
        yield d
    finally:
        if keep:
            print(f"(synthetic files kept in {d})")
        else:
            shutil.rmtree(d, ignore_errors=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(paths):
    return {p: (sha256_file(p), os.stat(p).st_mtime_ns) for p in paths}


def changed(snap):
    """Names of files whose bytes or mtime differ from the snapshot."""
    out = []
    for p, (h, m) in snap.items():
        if not os.path.isfile(p) or sha256_file(p) != h or os.stat(p).st_mtime_ns != m:
            out.append(os.path.basename(p))
    return out


def read_text(path):
    if not os.path.isfile(path):
        return None
    with open(path, encoding="utf-8", errors="replace") as fh:
        return fh.read()


def listing(d):
    return sorted(os.listdir(d)) if os.path.isdir(d) else []


# ------------------------------------------------- synthetic image generators
# A TIFF/EXIF block written from scratch: IFD0 (Make, Model, DateTime, Artist,
# pointers), an Exif IFD (DateTimeOriginal, BodySerialNumber) and a GPS IFD.
_ASCII, _SHORT, _LONG, _RATIONAL = 2, 3, 4, 5
_TYPE_SIZE = {_ASCII: 1, _SHORT: 2, _LONG: 4, _RATIONAL: 8}


def _ifd(entries, offset, bo):
    """entries: [(tag, type, count, raw_bytes)] -> bytes of an IFD placed at `offset`."""
    entries = sorted(entries)
    n = len(entries)
    data_off = offset + 2 + 12 * n + 4
    head, data = struct.pack(bo + "H", n), b""
    for tag, typ, count, raw in entries:
        if len(raw) <= 4:
            head += struct.pack(bo + "HHI", tag, typ, count) + raw.ljust(4, b"\0")
        else:
            head += struct.pack(bo + "HHII", tag, typ, count, data_off + len(data))
            data += raw + (b"\0" if len(raw) % 2 else b"")
    return head + struct.pack(bo + "I", 0) + data


def _ifd_size(entries):
    size = 2 + 12 * len(entries) + 4
    for _, _, _, raw in entries:
        if len(raw) > 4:
            size += len(raw) + (len(raw) % 2)
    return size


def tiff_block(fields, big_endian=False):
    """fields: dict with make, model, artist, datetime ('YYYY:MM:DD HH:MM:SS'), serial,
    gps=((d,m,s_x100), 'N'|'S', (d,m,s_x100), 'E'|'W')."""
    bo = ">" if big_endian else "<"
    asc = lambda s: s.encode("ascii") + b"\0"
    rat = lambda trip: b"".join(struct.pack(bo + "II", v, den) for v, den in
                                ((trip[0], 1), (trip[1], 1), (trip[2], 100)))
    ifd0 = [(0x010F, _ASCII, len(asc(fields["make"])), asc(fields["make"])),
            (0x0110, _ASCII, len(asc(fields["model"])), asc(fields["model"])),
            (0x0132, _ASCII, 20, asc(fields["datetime"])),
            (0x013B, _ASCII, len(asc(fields["artist"])), asc(fields["artist"])),
            (0x8769, _LONG, 1, b"\0\0\0\0"), (0x8825, _LONG, 1, b"\0\0\0\0")]
    exif = [(0x9003, _ASCII, 20, asc(fields["datetime"])),
            (0xA431, _ASCII, len(asc(fields["serial"])), asc(fields["serial"]))]
    lat, latref, lon, lonref = fields["gps"]
    gps = [(0x0001, _ASCII, 2, asc(latref)), (0x0002, _RATIONAL, 3, rat(lat)),
           (0x0003, _ASCII, 2, asc(lonref)), (0x0004, _RATIONAL, 3, rat(lon))]
    off0 = 8
    off_exif = off0 + _ifd_size(ifd0)
    off_gps = off_exif + _ifd_size(exif)
    ifd0 = [e if e[0] not in (0x8769, 0x8825) else
            (e[0], e[1], e[2], struct.pack(bo + "I", off_exif if e[0] == 0x8769 else off_gps)) for e in ifd0]
    header = (b"MM" if big_endian else b"II") + struct.pack(bo + "HI", 42, 8)
    return header + _ifd(ifd0, off0, bo) + _ifd(exif, off_exif, bo) + _ifd(gps, off_gps, bo)


def gps_rational_bytes(trip, big_endian=False):
    bo = ">" if big_endian else "<"
    return b"".join(struct.pack(bo + "II", v, d) for v, d in ((trip[0], 1), (trip[1], 1), (trip[2], 100)))


def _seg(marker, payload):
    return bytes([0xFF, marker]) + struct.pack(">H", len(payload) + 2) + payload


def jpeg_bytes(extra_segments=(), comment=None):
    """A valid 8x8 mid-grey baseline JPEG written from scratch (one DC-only block).
    extra_segments: list of (marker, payload) inserted after APP0 (e.g. EXIF, XMP)."""
    out = b"\xff\xd8" + _seg(0xE0, b"JFIF\0\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    for marker, payload in extra_segments:
        out += _seg(marker, payload)
    if comment:
        out += _seg(0xFE, comment)
    out += _seg(0xDB, b"\x00" + b"\x01" * 64)                                   # DQT, all ones
    out += _seg(0xC0, b"\x08\x00\x08\x00\x08\x01\x01\x11\x00")                   # SOF0 8x8, 1 comp
    out += _seg(0xC4, b"\x00" + b"\x01" + b"\x00" * 15 + b"\x00")               # DHT DC: '0' -> cat 0
    out += _seg(0xC4, b"\x10" + b"\x01" + b"\x00" * 15 + b"\x00")               # DHT AC: '0' -> EOB
    out += _seg(0xDA, b"\x01\x01\x00\x00\x3f\x00")                               # SOS
    out += b"\x3f"                                                              # bits 00 + padding
    return out + b"\xff\xd9"


def exif_segment(tiff):
    return (0xE1, b"Exif\0\0" + tiff)


def xmp_segment(xml_text):
    return (0xE1, b"http://ns.adobe.com/xap/1.0/\0" + xml_text.encode("utf-8"))


def jpeg_segments(data):
    """[(marker, payload)] for every marker segment, plus the entropy-coded bytes."""
    segs, scan, i = [], b"", 2
    if data[:2] != b"\xff\xd8":
        return None, None
    while i < len(data) - 1:
        if data[i] != 0xFF:
            return segs, scan  # malformed
        marker = data[i + 1]
        i += 2
        if marker == 0xD9:
            break
        if marker in range(0xD0, 0xD8) or marker == 0x01:
            continue
        ln = struct.unpack(">H", data[i:i + 2])[0]
        segs.append((marker, data[i + 2:i + ln]))
        i += ln
        if marker == 0xDA:
            j = i
            while j < len(data) - 1 and not (data[j] == 0xFF and data[j + 1] not in (0x00, *range(0xD0, 0xD8))):
                j += 1
            scan += data[i:j]
            i = j
    return segs, scan


def png_bytes(text_chunks=(), time_tuple=None, exif=None):
    """A valid 1x1 grey PNG written from scratch, with optional tEXt, tIME and eXIf."""
    def chunk(kind, body):
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body) & 0xFFFFFFFF)
    out = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0))
    for k, v in text_chunks:
        out += chunk(b"tEXt", k.encode("latin-1") + b"\0" + v.encode("latin-1"))
    if time_tuple:
        out += chunk(b"tIME", struct.pack(">HBBBBB", *time_tuple))
    if exif:
        out += chunk(b"eXIf", exif)
    out += chunk(b"IDAT", zlib.compress(b"\x00\x80"))
    return out + chunk(b"IEND", b"")


def png_chunks(data):
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    i, out = 8, []
    while i + 8 <= len(data):
        ln = struct.unpack(">I", data[i:i + 4])[0]
        out.append((data[i + 4:i + 8], data[i + 8:i + 8 + ln]))
        i += 12 + ln
    return out


def write_bytes(path, data, mtime=None):
    with open(path, "wb") as fh:
        fh.write(data)
    if mtime is not None:
        os.utime(path, (mtime, mtime))
    return path


def write_text(path, text):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        fh.write(text)
    return path
