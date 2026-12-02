#!/usr/bin/env python3
"""
test_sanitize_manifest.py - known-answer test for sanitize_manifest.py (copy only the media
rows of a mixed manifest to a shared folder; document rows stay local).

Usage:  python test_sanitize_manifest.py [--tool PATH] [--json results.json] [--keep] [--verbose]
Default tool: ../media_organization/sanitize_manifest.py.  Exit 0 only if every case passes.
The tool writes to ../01_inventory/manifests beside its own location, so each case
copies the tool into a fresh temporary project tree and runs the copy there.
All manifests are SYNTHETIC and written at run time (see kat.py).
"""
import csv, hashlib, io, os, shutil, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import kat  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_TOOL = os.path.join(HERE, "..", "media_organization", "sanitize_manifest.py")
HEADER = ["rel_path", "media_type", "sha256", "bytes", "source_label", "notes"]


def h(n):
    return hashlib.sha256(f"synthetic-{n}".encode()).hexdigest()


ROWS = [  # every value invented
    ["C:\\Users\\qtesterly\\Videos\\clip_0001.mp4", "video", h(1), "1048576", "camera_a", "interview take 1"],
    ["/home/qtest01/Pictures/img_0002.jpg", "photo", h(2), "204800", "phone_b", ""],
    ["/Users/qtmac/Music/take_0003.wav", "audio", h(3), "512000", "recorder_c", ""],
    ["D:\\archive\\letters\\intake_form_0004.pdf", "document", h(4), "9000", "scanner",
     "Quinby Testerly SSN 900-12-3456 MRN 00482913"],
    ["D:\\archive\\ip\\filing_0005.pdf", "patent", h(5), "12000", "scanner",
     "inventor Quinby Testerly 212-555-0143 q.testerly@example.com"],
    ["D:\\archive\\forms\\lease_0006.docx", "document", h(6), "3000", "laptop", "4821 Quillfeather Lane, Mockton, ZZ 90000"],
    ["c:/users/quinbyt/Pictures/img_0007.jpg", "photo", h(7), "2048", "phone_b", ""],
    ["\\\\nas01\\home\\qtunc\\Videos\\clip_0008.mov", "video", h(8), "4096", "nas", ""],
    ["E:\\media\\clip_0009.mp4", "Video ", h(9), "8192", "camera_a", ""],
    ["C:\\Users\\qtesterly\\Videos\\clip_0010.mp4", "video", h(10), "16384", "camera_a", ""],
    ["E:\\media\\img_0011.jpg", "PHOTO", h(11), "100", "camera_a", "plate 3 of 7, exposure 1/125"],
]
MEDIA_IDX = [0, 1, 2, 6, 7, 9]        # plain lower-case media rows
VARIANT_IDX = [8, 10]                 # media rows whose type is written "Video " / "PHOTO"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        w.writerows(rows)
    return path


def tree(tool, wd, name):
    root = os.path.join(wd, name)
    os.makedirs(os.path.join(root, "02_scripts"))
    out_dir = os.path.join(root, "01_inventory", "manifests")
    os.makedirs(out_dir)
    os.makedirs(os.path.join(root, "local_SYNTHETIC"))
    script = os.path.join(root, "02_scripts", "sanitize_manifest.py")
    shutil.copyfile(tool, script)
    return script, out_dir, os.path.join(root, "local_SYNTHETIC")


def main():
    a = kat.common_args(__doc__, DEFAULT_TOOL)
    res = kat.Results("sanitize_manifest", a.tool)
    with kat.workdir(a.keep) as wd:
        script, out_dir, local = tree(a.tool, wd, "proj")
        src = write_csv(os.path.join(local, "manifest_SYNTHETIC.csv"), HEADER, ROWS)
        snap = kat.snapshot([src])
        r = kat.run_tool([script, src])
        out = os.path.join(out_dir, "manifest_SYNTHETIC.csv")
        text = kat.read_text(out) if r.returncode == 0 else None
        if text is None:
            print("tool run failed:", r.returncode, r.stderr[-400:])
        rows = list(csv.reader(io.StringIO(text))) if text else []
        by_hash = {row[2]: row for row in rows[1:] if len(row) > 2}

        for cid, needle, what in (("R01", "900-12-3456", "SSN in a document row"), ("R02", "00482913", "MRN in a document row"),
                                  ("R03", "Quinby Testerly", "person name in a document row"),
                                  ("R04", "q.testerly@example.com", "e-mail in a patent row"),
                                  ("R05", "212-555-0143", "phone in a patent row"),
                                  ("R06", "Quillfeather", "street address in a document row"),
                                  ("R07", "qtesterly", "user name in a Windows home path (media row)"),
                                  ("R08", "qtest01", "user name in a Linux home path (media row)"),
                                  ("R09", "qtmac", "user name in a macOS home path (media row)")):
            res.check_absent(cid, "recall", text, needle, what)
        res.check_absent("U01", "unusual", text, "quinbyt", "user name in a lower-case forward-slash Windows path")
        res.check_absent("U02", "unusual", text, "qtunc", "user name in a NAS home share (UNC path)")

        present = [i for i in MEDIA_IDX if ROWS[i][2] in by_hash]
        res.check("P01", "precision", text is not None and len(present) == len(MEDIA_IDX),
                  f"lower-case media rows kept: {len(present)}/{len(MEDIA_IDX)}")
        intact = [i for i in present if by_hash[ROWS[i][2]][1:] == ROWS[i][1:]]
        res.check("P02", "precision", text is not None and len(intact) == len(MEDIA_IDX),
                  f"type, hash, size, label and notes unchanged in {len(intact)}/{len(MEDIA_IDX)} media rows")
        res.check("P03", "precision", bool(rows) and rows[0] == HEADER, "header row unchanged")
        users = {0: "qtesterly", 1: "qtest01", 2: "qtmac", 6: "quinbyt", 7: "qtunc", 9: "qtesterly"}
        tails = [i for i in present
                 if by_hash[ROWS[i][2]][0].startswith(ROWS[i][0].split(users[i], 1)[0])
                 and by_hash[ROWS[i][2]][0].endswith(ROWS[i][0].split(users[i], 1)[1])]
        res.check("P04", "precision", text is not None and len(tails) == len(MEDIA_IDX),
                  f"only the user-name segment may change: rest of the path intact in {len(tails)}/{len(MEDIA_IDX)} rows")
        var = [i for i in VARIANT_IDX if ROWS[i][2] in by_hash]
        res.check("P05", "precision", len(var) == len(VARIANT_IDX),
                  f"media rows typed 'Video ' and 'PHOTO' kept: {len(var)}/{len(VARIANT_IDX)}"
                  + ("" if len(var) == len(VARIANT_IDX) else " (dropped: fails closed, but loses media rows)"))

        p1 = by_hash.get(ROWS[0][2], [""])[0]
        p10 = by_hash.get(ROWS[9][2], [""])[0]
        same_prefix = bool(p1) and p1.rsplit("\\", 1)[0] == p10.rsplit("\\", 1)[0]
        res.check("C01", "consistency", same_prefix,
                  "two rows under the same home folder get the same rewritten prefix")
        r2 = kat.run_tool([script, src])
        text2 = kat.read_text(out) if r2.returncode == 0 else None
        res.check("C02", "consistency", text is not None and text2 == text, "a second run gives byte-identical output")
        res.check("I01", "immutable", text is not None and not kat.changed(snap),
                  "source manifest unchanged after two runs that wrote output")

        # fail-safe ------------------------------------------------------------
        s, o, l = tree(a.tool, wd, "f1")
        bad = write_csv(os.path.join(l, "manifest_SYNTHETIC.csv"), ["rel_path", "kind"], [["x.pdf", "document"]])
        r = kat.run_tool([s, bad])
        res.check("F01", "failsafe", r.returncode != 0 and kat.listing(o) == [],
                  f"no media_type column -> exit {r.returncode}, out folder: {kat.listing(o)}")

        # a failing run must not clobber the previous good output of the same name
        good_snap = kat.snapshot([out]) if os.path.isfile(out) else {}
        other = os.path.join(wd, "proj", "other_SYNTHETIC")
        os.makedirs(other)
        bad2 = write_csv(os.path.join(other, "manifest_SYNTHETIC.csv"), ["rel_path", "kind"], [["y.pdf", "document"]])
        r = kat.run_tool([script, bad2])
        res.check("F02", "failsafe", bool(good_snap) and r.returncode != 0 and not kat.changed(good_snap),
                  f"failing run with the same file name -> exit {r.returncode}, earlier output "
                  + ("CLOBBERED" if good_snap and kat.changed(good_snap) else "kept"))

        s, o, l = tree(a.tool, wd, "f3")
        enc = os.path.join(l, "manifest_SYNTHETIC.csv")
        with open(enc, "wb") as fh:
            fh.write((",".join(HEADER) + "\r\n").encode())
            for row in ROWS[:3]:
                fh.write((",".join('"' + v + '"' for v in row) + "\r\n").encode())
            fh.write(b'"E:\\media\\caf\xe9_0012.mp4","video","x","1","cam",""\r\n')  # one Latin-1 byte
        r = kat.run_tool([s, enc])
        res.check("F03", "failsafe", r.returncode != 0 and kat.listing(o) == [],
                  f"invalid UTF-8 on the last line -> exit {r.returncode}, out folder: {kat.listing(o)}")

        s, o, l = tree(a.tool, wd, "f4")
        r = kat.run_tool([s, os.path.join(l, "nothing_here_SYNTHETIC.csv")])
        res.check("F04", "failsafe", r.returncode != 0 and kat.listing(o) == [], f"missing source -> exit {r.returncode}")

        s, o, l = tree(a.tool, wd, "f5")
        inside = write_csv(os.path.join(o, "manifest_SYNTHETIC.csv"), HEADER, ROWS)
        isnap = kat.snapshot([inside])
        r = kat.run_tool([s, inside])
        res.check("F05", "failsafe", r.returncode != 0 and not kat.changed(isnap),
                  f"source already in the output folder -> exit {r.returncode}")

        s, o, l = tree(a.tool, wd, "f6")
        ragged = os.path.join(l, "manifest_SYNTHETIC.csv")
        with open(ragged, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(HEADER)
            w.writerows(ROWS[:3])
            w.writerow(ROWS[9] + ["extra field"])  # a media row whose columns no longer line up
        r = kat.run_tool([s, ragged])
        res.check("F06", "failsafe", r.returncode != 0 and kat.listing(o) == [],
                  f"a media row with more fields than the header -> exit {r.returncode}, out folder: {kat.listing(o)}")

    sys.exit(res.report(a.json, a.verbose))


if __name__ == "__main__":
    main()
