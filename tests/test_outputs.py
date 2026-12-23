"""Run after repro.py quick with the analysis interpreter."""
import csv
import json
from pathlib import Path
import unittest

OUTPUT = Path(__file__).resolve().parents[1] / "results" / "paper-from-reference"


class PaperOutputs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads((OUTPUT / "verify_report.json").read_text(encoding="utf-8"))

    def test_catalogue(self):
        counts = self.report["printed"]
        self.assertEqual(counts["computed"], 484)
        self.assertEqual(self.report["additional"]["computed"], 24)
        self.assertEqual(self.report["additional"]["reproduced"], 24)
        self.assertEqual(counts["reproduced"], counts["computed"])
        self.assertFalse(counts["not_reproduced"])
        self.assertFalse(counts["not_computed"])

    def test_files(self):
        files = self.report["outputs"]
        self.assertEqual(len(files), 9)
        for entry in files:
            with self.subTest(path=entry["file"]):
                image = entry["file"].endswith(".png")
                self.assertEqual(entry["status"], "pixel-identical" if image else "identical")

    def test_open_human_site(self):
        with (OUTPUT / "tables/SupplementaryTable3_tunneling.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = [row for row in csv.DictReader(f)
                    if row["Model"] == "7UA4, deposited" and row["T (K)"] == "310"]
        self.assertEqual(len(rows), 1)
        self.assertEqual(float(rows[0]["Tunneling fraction (%)"]), 93.7)
        self.assertEqual(float(rows[0]["Barrier (kcal/mol)"]), 4.22)


if __name__ == "__main__":
    unittest.main()
