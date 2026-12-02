# Known issues

Every tool in this repository was run against a known-answer test suite on 1 December 2026: synthetic inputs, a right answer fixed before each run, and one test case or more for each promise in the tool's header. A test counts only if it can fail, so each suite was also pointed at a script that does nothing and had to score zero.

The tests found the problems below. Fixes are being reviewed one tool at a time. Until a tool is marked fixed, use it with the workaround shown.

Limits of the testing: the suites were written and run on Linux. Speech-to-text, source-separation and vision models were replaced by labelled stand-ins, and no camera, printer or GPU was used. A first run of six suites on Windows gave the same result for two tools and one more failure for each of two others; two suites could not finish there because the test code itself uses a Linux-only call. Results on Windows are therefore incomplete.

## Use with care until fixed

| Tool | Issue | Until fixed |
|---|---|---|
| `media_organization/backup_media.py` | If a different file already sits at the destination path, it is overwritten. Verification compares size and the first and last 64 KiB, not the whole file. | Back up into an empty destination. Verify important copies with a full hash. |
| `capture_station/stamp_colophon.py` | If saving fails part-way, the original document can be left unreadable. Existing Author and Comments fields are overwritten. | Work on copies. |
| `capture_station/prep_listing_photos.py` | If `--out` is the source folder and names coincide, the source photo is overwritten. A JPEG comment in the source is carried into the output. Orientation is dropped without being applied. | Always give a separate `--out` folder. Check outputs for comments before publishing. |
| `audio_pipeline/serve_audition.py` | Serves and lists the folder above the one it sits in (on the loopback address only). | Run it from a folder whose parent holds nothing private. |
| `audio_pipeline/clean_and_split.py` | On the fall-back path a crafted file name can be run as a shell command. On Windows, when its output is sent to a file or to another program, it stops at its first status line and processes nothing. | Use it only on files you named yourself. On Windows, run it in a console window without redirecting its output. |
| `audio_pipeline/highlight_clip.py` | If the input folder is also the output folder, an original named `<name>_highlight.mp4` is overwritten. A video with no audio stops the whole run. | Use a separate output folder. |

## Wrong or missing results

| Tool | Issue |
|---|---|
| `audio_pipeline/batch_captions.py` | Two files with the same stem in one folder share one output: the second transcript overwrites the first, and the manifest reports both done. A placeholder prompt is sent to the model unless you replace it. |
| `audio_pipeline/captions.py` | Two inputs with the same name: the second overwrites the first's captions. |
| `audio_pipeline/bed_prep.py` | A voiceover shorter than `--duration` cuts the bed to the voiceover's length. |
| `media_organization/extract_capture_dates.py` | When media cannot be reached, or ffprobe or Pillow is missing, rows are stamped with the fallback date and marked done. |
| `media_organization/extract_thumbs.py` | Clips shorter than 10 seconds get no thumbnail. |
| `capture_station/match_inventory_to_tree.py` | Relies on `signal.SIGALRM`, which Python on Windows does not have. Pointing `--out` at the inventory overwrites it. |
| `capture_station/crosscheck_hash_inventories.py` | Rows that could not be hashed are reported as duplicates of each other. Inventories whose names shorten to the same label replace one another. |
| `capture_station/keyframe_gate.py` | A keyframe that failed to write is still listed in the manifest. |
| `capture_station/pdf_ocr_to_docx.py` | If the model server is down or returns junk, the PDF is still reported as converted, and a later resume skips it. |
| `capture_station/qwen_bench.py` | The scorer counts JSON field names as model output, so scores read slightly high. |
| `capture_station/make_aruco_placards.py` | The default run prints 5 of the 14 markers. The 100 mm scale bar measures 100.4 mm. |

## Fixed

| Tool | Issue | Fixed in |
|---|---|---|
| `blinding/blinding_harness.py` | Image metadata (capture date, GPS, camera serial, author, file time) passed into the blinded images. | `9de7dcb` |
| `media_organization/sanitize_manifest.py` | User names inside file paths could pass into the shared manifest. Rows typed "Video " or "PHOTO" were dropped. A failing run could overwrite the previous good output. | `9de7dcb` |

The suites for the two fixed tools are in `tests/`; each other suite will be added with its fix. A report of a problem not listed here is welcome as an issue.
