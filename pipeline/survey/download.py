"""Download the mmCIF files of the survey from the RCSB and check them against the SHA-256 values of the files that were used for the paper.

Usage: python -I download.py SURVEY_FOLDER PDB_FILES_JSON [PDB_ID ...] [--strict]
Each file is downloaded into a new, empty folder SURVEY_FOLDER/files/.incoming-<ID>-<n>/ and moved to SURVEY_FOLDER/files/<ID>/<ID>.cif.gz once it
is complete.  A file that is already present with the expected checksum is kept.  Writes SURVEY_FOLDER/download_report.json.  Only matching files enter the survey. A mismatch stops the run and is recorded in the report.
The --strict option remains accepted for compatibility.
"""
import hashlib
import itertools
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

USER_AGENT = "ryr2-proton-tunneling-repro/5.1 (reproduction package)"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(url, target, attempts=4):
    for attempt in range(attempts):
        try:
            source = url if attempt % 2 == 0 else url.rsplit("/", 1)[0] + "/" + url.split("/")[-1].lower()
            request = urllib.request.Request(source, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=60) as response, open(target, "wb") as handle:
                shutil.copyfileobj(response, handle)
            return
        except OSError as error:
            if attempt == attempts - 1:
                raise
            print(f"  retry {attempt + 1} after {error}", flush=True)
            time.sleep(10 * (attempt + 1))


def main():
    arguments = [a for a in sys.argv[1:] if not a.startswith("--")]
    survey, catalogue = Path(arguments[0]).resolve(), json.loads(Path(arguments[1]).read_text(encoding="utf-8"))
    wanted = arguments[2:] or sorted(catalogue)
    files = survey / "files"
    files.mkdir(parents=True, exist_ok=True)
    report = {}
    for pdb in wanted:
        entry = catalogue[pdb]
        final = files / pdb / f"{pdb}.cif.gz"
        if final.exists() and sha256(final) == entry["sha256"]:
            report[pdb] = {"sha256": entry["sha256"], "matches": True, "downloaded": False}
            continue
        for n in itertools.count():
            incoming = files / f".incoming-{pdb}-{n}"
            if not incoming.exists():
                break
        incoming.mkdir()
        partial = incoming / f"{pdb}.cif.gz"
        fetch(entry["url"], partial)
        size = partial.stat().st_size
        digest = sha256(partial)
        matches = digest == entry["sha256"]
        if matches:
            final.parent.mkdir(parents=True, exist_ok=True)
            partial.replace(final)
        else:
            partial.unlink()
        incoming.rmdir()
        report[pdb] = {"sha256": digest, "expected": entry["sha256"], "matches": matches, "downloaded": True}
        print(f"{pdb} {'ok' if matches else 'DIFFERS FROM THE FILE USED FOR THE PAPER'} ({size} bytes)", flush=True)
    (survey / "download_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8", newline="\n")
    differing = [pdb for pdb, r in report.items() if not r["matches"]]
    print(f"{len(report)} files; {len(report) - len(differing)} identical to the files used for the paper; differing: {differing or 'none'}")
    if differing:
        raise SystemExit("PDB checksum mismatch. See download_report.json and restore the listed files from a matching archive.")


if __name__ == "__main__":
    main()
