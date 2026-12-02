#!/usr/bin/env python3
"""
test_blinding_harness.py - known-answer test for blinding_harness.py (strip every cue to
capture date, phase, file name and subject before a rater sees the images).

Usage:  python test_blinding_harness.py [--tool PATH] [--json results.json] [--keep] [--verbose]
Default tool: ../blinding/blinding_harness.py.  Exit 0 only if every case passes.
Images are generated from scratch at run time (8x8 grey JPEG, 1x1 grey PNG) with
SYNTHETIC EXIF, GPS, XMP, comments, PNG text and time chunks; see kat.py.
Case P04 (decode check) runs only when Pillow is installed; it is reported either way.
"""
import csv, io, json, os, re, sys, calendar

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kat  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TOOL = os.path.join(HERE, "..", "blinding", "blinding_harness.py")

GPS1 = ((12, 34, 5678), "N", (98, 7, 6543), "W")
GPS2 = ((11, 22, 3344), "S", (77, 6, 5544), "E")
NAMES = [b"Quinby Testerly", b"Brennick Oxtaller", b"qtesterly"]
DATES_TXT = [b"2019:03:04", b"2020:09:15", b"2019-03-04", b"2020-09-15"]
SERIAL = b"SN-900123"
TRAILER = b"TRAILER-NOTE-Testerly"
ITEMS = [  # item_id, filename, date, phase, subject, mrn   (all SYNTHETIC)
    ("s1", "IMG_20190304_before_Testerly.jpg", "2019-03-04", "before", "Quinby Testerly", "00482913"),
    ("s2", "IMG_20200915_after_Testerly.jpg", "2020-09-15", "after", "Quinby Testerly", "00482913"),
    ("s3", "IMG_20190304_before_Oxtaller.png", "2019-03-04", "before", "Brennick Oxtaller", "00559876"),
    ("s4", "IMG_20200915_after_Oxtaller.jpg", "2020-09-15", "after", "Brennick Oxtaller", "00559876"),
]


def epoch(y, m, d, hh=10):
    return calendar.timegm((y, m, d, hh, 11, 12, 0, 0, 0))


def make_images(imgdir):
    f1 = dict(make="SynthCam", model="SC-1", artist="Quinby Testerly", datetime="2019:03:04 10:11:12",
              serial=SERIAL.decode(), gps=GPS1)
    f2 = dict(f1, datetime="2020:09:15 08:00:00", gps=GPS2)
    kat.write_bytes(os.path.join(imgdir, ITEMS[0][1]),
                    kat.jpeg_bytes([kat.exif_segment(kat.tiff_block(f1))], comment=b"scanned by qtesterly"),
                    epoch(2019, 3, 4))
    kat.write_bytes(os.path.join(imgdir, ITEMS[1][1]),
                    kat.jpeg_bytes([kat.exif_segment(kat.tiff_block(f2, big_endian=True))]) + TRAILER,
                    epoch(2020, 9, 15))
    kat.write_bytes(os.path.join(imgdir, ITEMS[2][1]),
                    kat.png_bytes([("Author", "Brennick Oxtaller"), ("Comment", "before, 2019-03-04")],
                                  (2019, 3, 4, 10, 11, 12), kat.tiff_block(dict(f1, artist="Brennick Oxtaller"))),
                    epoch(2019, 3, 4))
    xmp = ('<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
           '<rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmlns:exif="http://ns.adobe.com/exif/1.0/" '
           'xmlns:dc="http://purl.org/dc/elements/1.1/" xmp:CreateDate="2020-09-15T08:00:00" '
           'exif:GPSLatitude="11,22.3344S" dc:creator="Brennick Oxtaller"/></rdf:RDF></x:xmpmeta>')
    kat.write_bytes(os.path.join(imgdir, ITEMS[3][1]), kat.jpeg_bytes([kat.xmp_segment(xmp)]), epoch(2020, 9, 15))


def write_manifest(path, items):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["item_id", "filename", "date", "phase", "subject", "mrn"])
        w.writerows(items)
    return path


def seal(tool, manifest, outdir, imgdir=None, seed="7"):
    argv = [tool, "seal", "--manifest", manifest, "--outdir", outdir, "--seed", seed]
    if imgdir:
        argv += ["--images-dir", imgdir]
    return kat.run_tool(argv)


def blinded_files(outdir):
    d = os.path.join(outdir, "blinded_images")
    return {f: open(os.path.join(d, f), "rb").read() for f in kat.listing(d)}


def code_to_item(outdir):
    try:
        key = json.load(open(os.path.join(outdir, "_SEAL_KEY.local.json"), encoding="utf-8"))
        return {m["blind_code"]: m["item_id"] for m in key["map"]}
    except (OSError, ValueError, KeyError):
        return None


def main():
    a = kat.common_args(__doc__, DEFAULT_TOOL)
    res = kat.Results("blinding_harness", a.tool)
    with kat.workdir(a.keep) as wd:
        imgdir = os.path.join(wd, "imgs_SYNTHETIC")
        os.mkdir(imgdir)
        make_images(imgdir)
        man = write_manifest(os.path.join(wd, "manifest_SYNTHETIC.csv"), ITEMS)
        sources = [man] + [os.path.join(imgdir, it[1]) for it in ITEMS]
        snap = kat.snapshot(sources)
        src_mtimes = [os.stat(p).st_mtime for p in sources[1:]]

        out = os.path.join(wd, "blinded")
        r = seal(a.tool, man, out, imgdir)
        ok = r.returncode == 0
        if not ok:
            print("seal failed:", r.returncode, r.stderr[-400:])
        worklist = kat.read_text(os.path.join(out, "blinded_worklist.csv")) if ok else None
        receipt = kat.read_text(os.path.join(out, "SEAL_RECEIPT.json")) if ok else None
        blinded = blinded_files(out) if ok else {}
        c2i = code_to_item(out) if ok else None
        item_of = {}
        if c2i:
            for f in blinded:
                item_of[f] = c2i.get(os.path.splitext(f)[0])
        allbytes = b"".join(blinded.values()) if len(blinded) == len(ITEMS) else None

        truth_values = [v for it in ITEMS for v in it[1:]]  # filename, date, phase, subject, MRN
        for cid, text, what in (("R01", worklist, "rater worklist"), ("R02", receipt, "seal receipt")):
            if text is None:
                res.check(cid, "recall", False, f"{what}: no output")
                continue
            leaks = sorted({v for v in truth_values if v not in ("before", "after") and v in text} |
                           {p for p in ("before", "after") if re.search(rf"\b{p}\b", text)})
            res.check(cid, "recall", not leaks, f"{what} carries no truth value" + (f" (LEAKS: {leaks})" if leaks else ""))
        names = list(blinded)
        bad = [f for f in names if re.search(r"(?i)testerly|oxtaller|before|after|2019|2020|IMG_", f)]
        res.check("R03", "recall", len(names) == len(ITEMS) and not bad,
                  f"blinded image names neutral ({names})" if not bad else f"names leak: {bad}")

        def no_bytes(cid, cat, needles, what):
            if allbytes is None:
                return res.check(cid, cat, False, f"{what}: blinded images missing ({len(blinded)}/{len(ITEMS)})")
            pairs = [n if isinstance(n, tuple) else (n.decode("latin-1"), n) for n in needles]
            hits = sorted({label for label, n in pairs if n in allbytes})
            return res.check(cid, cat, not hits, f"{what}: " + (f"STILL PRESENT {hits}" if hits else "removed"))

        no_bytes("R04", "recall", [b"Exif\0\0"], "EXIF block in blinded images")
        no_bytes("R05", "recall", [("latitude", kat.gps_rational_bytes(GPS1[0])),
                                   ("longitude", kat.gps_rational_bytes(GPS1[2]))],
                 "GPS coordinates (little-endian EXIF)")
        no_bytes("R06", "recall", DATES_TXT, "capture-date text (EXIF, XMP, PNG text)")
        no_bytes("R07", "recall", NAMES, "person names (EXIF Artist, PNG text, JPEG comment, XMP creator)")
        no_bytes("R08", "recall", [SERIAL], "camera serial number")
        pngs = [b for f, b in blinded.items() if f.lower().endswith(".png")]
        if not pngs:
            res.check("R09", "recall", False, "no blinded PNG to inspect")
        else:
            kinds = sorted({k.decode() for k, _ in (kat.png_chunks(pngs[0]) or [])} & {"tEXt", "zTXt", "iTXt", "tIME", "eXIf"})
            res.check("R09", "recall", not kinds, "PNG text/time/eXIf chunks: " + (f"STILL PRESENT {kinds}" if kinds else "removed"))
        if not blinded:
            res.check("R10", "recall", False, "no blinded images")
        else:
            mt = [os.stat(os.path.join(out, "blinded_images", f)).st_mtime for f in blinded]
            leak = [m for m in mt if any(abs(m - s) < 2 for s in src_mtimes)]
            res.check("R10", "recall", not leak, "blinded file times do not repeat the capture times"
                      + (f" (LEAK: {len(leak)} file(s) carry the source mtime)" if leak else ""))

        # unusual formats
        no_bytes("U01", "unusual", [b"ns.adobe.com/xap", b"GPSLatitude"], "XMP packet (JPEG with XMP only)")
        no_bytes("U02", "unusual", [("latitude", kat.gps_rational_bytes(GPS2[0], True)),
                                    ("longitude", kat.gps_rational_bytes(GPS2[2], True))],
                 "GPS coordinates in big-endian EXIF")
        no_bytes("U03", "unusual", [TRAILER], "note appended after the JPEG end-of-image marker")
        tifdir = os.path.join(wd, "tif_SYNTHETIC")
        os.mkdir(tifdir)
        kat.write_bytes(os.path.join(tifdir, "scan_0005.tif"),
                        kat.tiff_block(dict(make="SynthCam", model="SC-1", artist="Quinby Testerly",
                                            datetime="2019:03:04 10:11:12", serial="SN-900123", gps=GPS1)))
        tman = write_manifest(os.path.join(wd, "tif_manifest_SYNTHETIC.csv"),
                              [("t1", "scan_0005.tif", "2019-03-04", "before", "Quinby Testerly", "00482913")])
        tout = os.path.join(wd, "blinded_tif")
        r = seal(a.tool, tman, tout, tifdir)
        tb = blinded_files(tout)
        leaked = any(b"Quinby Testerly" in b for b in tb.values())
        res.check("U04", "unusual", (r.returncode != 0 and not tb) or (tb and not leaked),
                  "TIFF with an Artist tag: " + ("refused, nothing sealed" if r.returncode != 0 and not tb else
                                                 ("copied WITH its metadata" if leaked else "copied, metadata gone")))

        # precision
        rows = list(csv.DictReader(io.StringIO(worklist))) if worklist else []
        codes = [r_["blind_code"] for r_ in rows]
        res.check("P01", "precision", len(rows) == len(ITEMS) and len(set(codes)) == len(ITEMS),
                  f"worklist lists every item once ({len(rows)} rows, {len(set(codes))} codes)")
        jpeg_ok, png_ok = [], []
        for f, b in blinded.items():
            item = next((it for it in ITEMS if it[0] == item_of.get(f)), None)
            if item is None:
                continue
            src = open(os.path.join(imgdir, item[1]), "rb").read()
            if f.lower().endswith(".jpg"):
                ss, sscan = kat.jpeg_segments(src)
                bs, bscan = kat.jpeg_segments(b)
                need = lambda segs: [s for s in (segs or []) if s[0] in (0xDB, 0xC0, 0xC4, 0xDA)]
                jpeg_ok.append(bs is not None and need(ss) == need(bs) and sscan == bscan)
            else:
                pc = lambda d: [c for c in (kat.png_chunks(d) or []) if c[0] in (b"IHDR", b"IDAT")]
                png_ok.append(bool(pc(b)) and pc(src) == pc(b))
        res.check("P02", "precision", len(jpeg_ok) == 3 and all(jpeg_ok),
                  f"JPEG picture data (tables + scan) unchanged in {sum(jpeg_ok)}/3 blinded copies")
        res.check("P03", "precision", len(png_ok) == 1 and all(png_ok), "PNG header and pixel data unchanged")
        try:
            from PIL import Image  # optional: decode check
            dec = []
            for f, b in blinded.items():
                item = next((it for it in ITEMS if it[0] == item_of.get(f)), None)
                if item:
                    s_im, b_im = Image.open(os.path.join(imgdir, item[1])), Image.open(io.BytesIO(b))
                    dec.append(s_im.size == b_im.size and s_im.convert("L").tobytes() == b_im.convert("L").tobytes())
            res.check("P04", "precision", len(dec) == len(ITEMS) and all(dec),
                      f"every blinded image decodes to the same pixels ({sum(dec)}/{len(ITEMS)}; Pillow)")
        except ImportError:
            print("  (P04 not run: Pillow is not installed)")

        # unblind round trip
        reads = os.path.join(wd, "reads_SYNTHETIC.csv")
        with open(reads, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["blind_code", "measure"])
            for c in codes:
                w.writerow([c, f"m-{c}"])
        r = kat.run_tool([a.tool, "unblind", "--outdir", out, "--reads", reads])
        ub = os.path.join(out, "unblinded_results.csv")
        ub_rows = list(csv.DictReader(open(ub, encoding="utf-8"))) if r.returncode == 0 and os.path.isfile(ub) else []
        joined = all(row.get("measure") == f"m-{row.get('blind_code')}" and c2i and c2i.get(row.get("blind_code")) == row.get("item_id")
                     and any(it[0] == row.get("item_id") and it[1] == row.get("filename") for it in ITEMS) for row in ub_rows)
        res.check("P05", "precision", len(ub_rows) == len(ITEMS) and joined,
                  "unblinding re-attaches every read to its true item and keeps all truth columns")

        # consistency
        res.check("C01", "consistency", bool(c2i) and sorted(c2i.values()) == sorted(it[0] for it in ITEMS)
                  and len(set(c2i)) == len(ITEMS), "each item has exactly one blind code in the sealed key")
        out2 = os.path.join(wd, "blinded_again")
        r2 = seal(a.tool, man, out2, imgdir)
        wl2 = kat.read_text(os.path.join(out2, "blinded_worklist.csv")) if r2.returncode == 0 else None
        res.check("C02", "consistency", worklist is not None and wl2 == worklist and code_to_item(out2) == c2i,
                  "the same --seed gives the same order and the same code->item map")

        res.check("I01", "immutable", worklist is not None and not kat.changed(snap),
                  "manifest and source images unchanged" + (f" (CHANGED: {kat.changed(snap)})" if kat.changed(snap) else ""))

        # fail-safe
        def nothing_in(d):
            return not os.path.isdir(d) or not kat.listing(d)

        empty = write_manifest(os.path.join(wd, "empty_SYNTHETIC.csv"), [])
        d = os.path.join(wd, "f1")
        r = seal(a.tool, empty, d, imgdir)
        res.check("F01", "failsafe", r.returncode != 0 and nothing_in(d), f"empty manifest -> exit {r.returncode}")
        many = write_manifest(os.path.join(wd, "many_SYNTHETIC.csv"),
                              [(f"x{i}", "", "2019-03-04", "before", "Quinby Testerly", "0") for i in range(27)])
        d = os.path.join(wd, "f2")
        r = seal(a.tool, many, d)
        res.check("F02", "failsafe", r.returncode != 0 and nothing_in(d), f"27 items for 26 codes -> exit {r.returncode}")
        miss = write_manifest(os.path.join(wd, "missing_SYNTHETIC.csv"),
                              list(ITEMS[:2]) + [("s9", "IMG_not_there.jpg", "2019-03-04", "before", "Quinby Testerly", "1")])
        d = os.path.join(wd, "f3")
        r = seal(a.tool, miss, d, imgdir)
        res.check("F03", "failsafe", r.returncode != 0 and nothing_in(d),
                  f"a listed image is missing -> exit {r.returncode}, " + ("nothing written" if nothing_in(d) else f"wrote {kat.listing(d)}"))
        key2 = os.path.join(out2, "_SEAL_KEY.local.json")
        k_snap = kat.snapshot([key2]) if os.path.isfile(key2) else {}
        r = seal(a.tool, man, out2, imgdir, seed="8")
        res.check("F04", "failsafe", bool(k_snap) and r.returncode != 0 and not kat.changed(k_snap),
                  f"re-sealing into a sealed folder -> exit {r.returncode}, key "
                  + ("OVERWRITTEN" if k_snap and kat.changed(k_snap) else "kept"))
        if os.path.isfile(key2):
            with open(key2, "a", encoding="utf-8") as fh:
                fh.write(" ")
        r = kat.run_tool([a.tool, "unblind", "--outdir", out2, "--reads", reads])
        res.check("F05", "failsafe", os.path.isfile(key2) and r.returncode != 0 and not os.path.isfile(os.path.join(out2, "unblinded_results.csv")),
                  f"edited key -> unblind exit {r.returncode}")
        er = kat.write_text(os.path.join(wd, "empty_reads_SYNTHETIC.csv"), "blind_code,measure\n")
        r = kat.run_tool([a.tool, "unblind", "--outdir", out, "--reads", er])
        res.check("F06", "failsafe", r.returncode != 0, f"empty reads -> unblind exit {r.returncode}")
        cdir = os.path.join(wd, "corrupt_SYNTHETIC")
        os.mkdir(cdir)
        whole = kat.jpeg_bytes([kat.exif_segment(kat.tiff_block(dict(make="SynthCam", model="SC-1", artist="Quinby Testerly",
                                                                     datetime="2019:03:04 10:11:12", serial="SN-900123", gps=GPS1)))])
        kat.write_bytes(os.path.join(cdir, "cut.jpg"), whole[:whole.index(b"Quinby Testerly") + 20])
        cman = write_manifest(os.path.join(wd, "corrupt_manifest_SYNTHETIC.csv"),
                              [("c1", "cut.jpg", "2019-03-04", "before", "Quinby Testerly", "00482913")])
        d = os.path.join(wd, "f7")
        r = seal(a.tool, cman, d, cdir)
        cb = blinded_files(d)
        leak = any(b"Quinby Testerly" in b for b in cb.values())
        res.check("F07", "failsafe", (r.returncode != 0 and nothing_in(d)) or (cb and not leak),
                  "truncated JPEG -> " + ("refused, nothing written" if r.returncode != 0 and nothing_in(d)
                                          else ("copied WITH the planted name" if leak else "copied without metadata")))
        res.check("I02", "immutable", worklist is not None and not kat.changed(snap), "sources unchanged after all fail-safe runs")

    sys.exit(res.report(a.json, a.verbose))


if __name__ == "__main__":
    main()
