"""Check downloading and cache reuse using a local stand-in for the upstream file."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class StructureDownloads(unittest.TestCase):
    def test_only_matching_files_enter_survey(self):
        script = Path(__file__).resolve().parents[1] / "pipeline/survey/download.py"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / "source.cif.gz"
            target = root / "files/7UA4/7UA4.cif.gz"
            catalogue = root / "files.json"
            checksum = hashlib.sha256(b"reference").hexdigest()
            entry = {"url": source.as_uri(), "sha256": checksum}
            catalogue.write_text(json.dumps({"7UA4": entry}), encoding="utf8")

            def download(expected):
                run = subprocess.run([sys.executable, "-I", str(script), str(root), str(catalogue)],
                                     capture_output=True, text=True)
                self.assertEqual(run.returncode, expected, run.stderr)
                if expected:
                    self.assertIn("PDB checksum mismatch", run.stderr)
                return json.loads((root / "download_report.json").read_text(encoding="utf8"))["7UA4"]

            source.write_bytes(b"changed")
            self.assertFalse(download(1)["matches"])
            self.assertFalse(target.exists())
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(b"previous")
            self.assertFalse(download(1)["matches"])
            self.assertEqual(target.read_bytes(), b"previous")
            source.write_bytes(b"reference")
            self.assertTrue(download(0)["matches"])
            self.assertEqual(target.read_bytes(), b"reference")
            source.unlink()
            self.assertFalse(download(0)["downloaded"])
