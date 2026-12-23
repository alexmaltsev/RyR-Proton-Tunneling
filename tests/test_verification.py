"""The 7UA3 exception requires a complete run and consistent electronic records."""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper"))
import verify  # noqa: E402


class ClosedLine(unittest.TestCase):
    """Build small synthetic checkpoint records for the verification tests only."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / verify.CLOSED_LINE
        self.data = json.loads((verify.REFERENCE / verify.CLOSED_LINE).read_text(encoding="utf-8"))
        free = Path("pdb_survey/qm/free/7UA3")
        base = json.loads((verify.REFERENCE / free / "manifest.json").read_text(encoding="utf-8"))
        charges = self.root / free / "embedding.csv"
        charges.parent.mkdir(parents=True)
        shutil.copyfile(verify.REFERENCE / free / "embedding.csv", charges)
        inputs = {"method": dict(base["method"], charge=base["qm_charge"], multiplicity=base["multiplicity"]),
                  "embedding_sha256": hashlib.sha256(charges.read_bytes()).hexdigest()}
        (self.path.parent / "inputs").mkdir(parents=True)
        for row in self.data["rows"]:
            name = row["point"]
            xyz = self.path.parent / "inputs" / (name + ".xyz")
            xyz.write_bytes(name.encode())
            record = {"success": True, "fractional_occupations": False, "electron_count": 120, "occupied_orbitals": 60,
                      "input": dict(inputs, xyz_sha256=hashlib.sha256(xyz.read_bytes()).hexdigest()),
                      "quantum_energy_Eh": row["energy_Eh"], "aufbau_gap_Eh": row["aufbau_gap_Eh"]}
            self.record(name).parent.mkdir(parents=True)
            self.record(name).write_text(json.dumps(record), encoding="utf-8")
        self.update(0.033)

    def record(self, name):
        return self.path.parent / "points" / "gpu" / name / "result.json"

    def update(self, delta):
        row = self.data["rows"][22]
        row["energy_Eh"] += delta / verify.EH_KCAL
        row["relative_kcal_mol"] += delta
        path = self.record(row["point"])
        record = json.loads(path.read_text(encoding="utf-8"))
        record["quantum_energy_Eh"] = row["energy_Eh"]
        path.write_text(json.dumps(record), encoding="utf-8")
        self.path.write_text(json.dumps(self.data), encoding="utf-8")

    def test_point_checks(self):
        self.assertEqual(verify.check_closed_line(self.root), "")
        self.update(0.03)
        self.assertIn("outside", verify.check_closed_line(self.root))
        self.record("q22").unlink()
        self.assertIn("missing", verify.check_closed_line(self.root))

    def test_electronic_checks(self):
        path = self.record("q22")
        record = json.loads(path.read_text(encoding="utf-8"))
        for field, value in (("electron_count", 119), ("fractional_occupations", True), ("success", False)):
            with self.subTest(field=field):
                path.write_text(json.dumps({**record, field: value}), encoding="utf-8")
                self.assertIn("invalid SCF", verify.check_closed_line(self.root))

    def test_closed_line_criterion_scope(self):
        files = [{"file": p.relative_to(verify.REFERENCE).as_posix(), "structural": [], "kind": "fixed", "numbers": 1,
                  "beyond_tolerance": int(p == verify.REFERENCE / verify.CLOSED_LINE)}
                 for pattern in verify.FILES for p in verify.REFERENCE.glob(pattern)]
        sections = {"closed_7UA3": {"missing": 0, "beyond": 0, "compared": 1}}
        counts = {"not_reproduced": [], "not_computed": 0, "last_digit": [], "computed": 1, "reproduced": 1}
        outputs = [{"file": name, "status": "identical" if name.endswith(".csv") else "pixel-identical"}
                   for name in verify.required_outputs(True)]

        def check(full=True, strict=False):
            return verify.verification_status(self.root, files, sections, counts, outputs, "full" if full else "partial", strict, counts)

        code, message = check()
        self.assertEqual(code, 0)
        self.assertEqual(message, "PASS. Full recomputation verified.")
        self.assertEqual(check(strict=True)[0], 1)
        self.assertEqual(check(full=False)[0], 1)
        figure = next(r for r in outputs if r["file"] == "figures/Figure3.png")
        for state in ("not produced", "size 10x10 differs from 20x20"):
            figure["status"] = state
            self.assertEqual(check()[0], 1)
        figure["status"] = "2 pixels differ"
        self.assertEqual(check()[0], 0)
        counts["not_computed"] = 1
        self.assertEqual(check()[0], 1)
        counts["not_computed"] = 0
        sections["closed_7UA3"]["beyond"] = 1
        self.assertEqual(check()[0], 1)
        sections["closed_7UA3"]["beyond"] = 0
        next(r for r in files if r["file"] != verify.CLOSED_LINE)["beyond_tolerance"] = 1
        self.assertEqual(check()[0], 1)


class VerificationScope(unittest.TestCase):
    def test_empty_results_fail_in_both_modes(self):
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for args in ([], ["--strict"]):
                with self.subTest(args=args):
                    self.assertEqual(verify.main([tmp, *args], stages=["paper"]), 1)
                    report = json.loads((Path(tmp) / "verify_report.json").read_text(encoding="utf8"))
                    self.assertIn("No fresh results", report["status"])

    def test_empty_spot_check_does_not_replace_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            sibling = Path(tmp) / "run-filled"
            sibling.mkdir()
            note = sibling / "notes.txt"
            note.write_text("keep", encoding="utf8")
            dest = Path(tmp) / "run"
            dest.mkdir()
            with self.assertRaisesRegex(SystemExit, "Missing fresh 7UA4"):
                verify.main([str(dest), "--fill-from-reference"], stages=["paper"])
            self.assertEqual(note.read_text(encoding="utf8"), "keep")

    def test_partial_is_explicit(self):
        files = [dict(file="survey", numbers=12, kind="fixed", beyond_tolerance=0, structural=[])]
        printed = {"not_reproduced": []}
        code, msg = verify.verification_status(Path("."), files, {}, printed, [], "partial", False, printed)
        self.assertEqual(code, 0)
        self.assertTrue(msg.startswith("PARTIAL VERIFICATION"))

    def test_reference_figure_is_required(self):
        counts = dict(not_computed=0, not_reproduced=[], last_digit=[], computed=1, reproduced=1)
        sections = {"survey": dict(compared=1, beyond=0, missing=0)}
        outputs = [{"file": name, "status": "identical" if name.endswith(".csv") else "pixel-identical"}
                   for name in verify.required_outputs(False) if name != "figures/Figure2.png"]
        code, msg = verify.verification_status(Path("."), [], sections, counts, outputs, "quick", False, counts)
        self.assertEqual(code, 1)
        self.assertIn("Figure2.png", msg)
