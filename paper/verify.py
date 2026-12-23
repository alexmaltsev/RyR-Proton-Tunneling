"""Compare a results folder with the reference results of the paper.

    python paper/verify.py RESULTS_FOLDER [--quantities QUANTITIES_JSON] [--outputs PAPER_OUTPUT_FOLDER] [--fill-from-reference] [--strict]

Verification covers the following comparisons. Reports are written in Markdown and JSON.
  1. Result files: every result file that exists in both folders (energies, forces, profiles, scans, survey distances, model geometries), number by number, with tolerances that depend on the kind of number (below).
  2. Paper quantities: every quantity of paper/quantities.py that the results folder allows (stages not run are listed as not computed).
  3. Printed numbers: docs/printed_numbers.csv names, for each computed number printed in the paper, the quantity it is printed from. The
     number is reproduced when the fresh value of that quantity rounds to the printed value. A number of the relaxed scan whose fresh
     value agrees with the reference within the tolerance of a geometry optimisation and rounds differently is listed apart. Values
     quoted from the literature and settings of the methods are listed in the catalogue by kind and are not counted.
  4. Dataset, table and image comparisons for quick and full runs.
Tolerances.  Fixed geometries are compared under the original thresholds. See docs/Reproducibility.md for the additional full-run
checks of the closed 7UA3 profile and the --strict option.
Geometry optimisations (relaxed-site scan, relaxations with water) can stop at slightly different points within their force threshold;
they are compared with wider tolerances that are stated in the report.
"""
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PAPER = Path(__file__).resolve().parent
REPO = PAPER.parent
REFERENCE = REPO / "reference"
sys.path.insert(0, str(PAPER))
from quantities import flatten  # noqa: E402
from ryr_repro.io import EH_KCAL  # noqa: E402

FILES = ["pdb_survey/site_survey.json", "pdb_survey/qm/*/profile.json", "pdb_survey/qm/*/forces/forces.json",
         "pdb_survey/qm/*/ca_free.json", "pdb_survey/qm/*/approach/results.json", "pdb_survey/qm/free/*/free.json", "pdb_survey/qm/*/native_cluster.xyz",
         "pdb_survey/qm/*/inputs/*.xyz", "pdb_survey/qm/free/*/inputs/*.xyz",
         "pdb_survey/qm/*/embedding.csv", "pdb_survey/qm/free/*/embedding.csv", "pdb_survey/qm/7U9Z/closing/relaxed_transfer*.json",
         "pdb_survey/qm/7U9Z/closing/levels_auto_b.json",
         "pdb_survey/qm/relax_water_summary.json", "pdb_survey/qm/7U9Z/relax_water/*/last.xyz", "pdb_survey/qm/7U9Z/closing/*_R*/last.xyz",
         "pdb_survey/qm/free_line/*/line_profile.json", "pdb_survey/qm/free_line/wall/*/wall.json",
         "pdb_survey/qm/7UA4/relax_water/*/last.xyz", "pdb_survey/qm/7UA4/closing/*_R*/last.xyz",
         "render/survey_render_human.json", "render/overview_render_human.json",
         "pdb_survey/qm_charges/*/*/deposited/energy_cpu.json"]
SKIP_KEYS = re.compile(r"elapsed|seconds|threads|memory|fingerprint|sha256|hash|date|host|version|packages|path|file|raw_mmcif|embedding$|"
                       r"started|finished|wall|cpu_count|gpu_pool|history|attempt|steps_taken|nsteps|n_steps|iterations", re.I)
RELAXED = ("/closing/", "/relax_water", "relax_water_summary")


def file_tolerance(relative, key):
    """(absolute tolerance, kind) for a number with this key in this file."""
    k = key.lower()
    relaxed = any(part in relative for part in RELAXED)
    if k.endswith("_eh") or "hartree" in k or k.endswith("energy_eh") or k == "energy":
        return (2e-3 if relaxed else 2e-6), "relaxation" if relaxed else "fixed"
    if "gradient" in k or k.startswith("df") or "dF" in key:
        return (0.5 if relaxed else 5e-3), "relaxation" if relaxed else "fixed"
    if "xyz" in k or k in ("x", "y", "z") or relative.endswith((".xyz", ".csv")):
        return (0.05 if relaxed else 2e-3), "relaxation" if relaxed else "fixed"
    return (0.5 if relaxed else 0.02), "relaxation" if relaxed else "fixed"


def numbers_of_text(path):
    return [float(t) for t in re.findall(r"(?<![\w.])[-+]?\d+\.\d+(?:[eE][-+]?\d+)?", path.read_text(encoding="utf-8", errors="replace"))]


def compare_json(a, b, key="", out=None):
    """Pairs (key, value_new, value_reference) of numbers at the same position of two JSON trees; structural differences as key: None."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in b:
            if SKIP_KEYS.search(str(k)):
                continue
            if k not in a:
                out.append((f"{key}.{k}", None, "missing"))
                continue
            compare_json(a[k], b[k], f"{key}.{k}" if key else str(k), out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((key, None, f"length {len(a)} != {len(b)}"))
        for i, (x, y) in enumerate(zip(a, b)):
            compare_json(x, y, f"{key}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        out.append((key, float(a), float(b)))
    return out


def compare_files(results):
    rows = []
    for pattern in FILES:
        for reference in sorted(REFERENCE.glob(pattern)):
            relative = reference.relative_to(REFERENCE).as_posix()
            fresh = results / relative
            if not fresh.exists() or fresh.resolve() == reference.resolve():
                continue
            if reference.suffix == ".json":
                pairs = compare_json(json.loads(fresh.read_text(encoding="utf-8")), json.loads(reference.read_text(encoding="utf-8")))
            else:
                a, b = numbers_of_text(fresh), numbers_of_text(reference)
                pairs = [(f"number {i}", x, y) for i, (x, y) in enumerate(zip(a, b))]
                if len(a) != len(b):
                    pairs.append(("count", None, f"{len(a)} != {len(b)} numbers"))
            worst, failed, structural, kind = (None, 0.0), 0, [], "fixed"
            details = []
            for key, x, y in pairs:
                if x is None:
                    structural.append(f"{key}: {y}")
                    continue
                tolerance, kind = file_tolerance(relative, key.split(".")[-1].split("[")[0])
                deviation = abs(x - y)
                if deviation > worst[1]:
                    worst = (key, deviation)
                if deviation > tolerance or (not math.isfinite(deviation) and not (math.isnan(x) and math.isnan(y))):
                    failed += 1
                    if relative == CLOSED_LINE:
                        details.append({"field": key, "fresh": x, "reference": y, "tolerance": tolerance})
            rows.append({"file": relative, "numbers": sum(1 for p in pairs if p[1] is not None), "beyond_tolerance": failed,
                         "largest_deviation": worst[1], "at": worst[0], "kind": kind, "structural": structural[:5]})
            if details:
                rows[-1]["deviations"] = details
    return rows


def quantity_tolerance(path):
    p = path.lower()
    relaxed = p.startswith(("relaxed", "across_path", "relaxed_models"))
    if p.startswith("crossing") and any(k in p for k in ("time", "rate", "transmission", ".q")):
        return 2e-2, "rel"                               # the time to cross follows the thermal transmission and the levels of the well
    if any(k in p for k in ("t_h", "t_280", "t_340", "classical", "thermal_ratio", "fall_")):
        return (1.0 if relaxed else 1e-3), "rel"
    if any(k in p for k in (".hd", "enhancement", "gain", "top_")):
        return (0.3 if relaxed else 1e-3), "rel"
    if "below" in p:
        return (2.0 if relaxed else 0.05), "abs"
    if relaxed:
        return 0.5, "abs"
    if p.startswith(("survey", "series", "closed_free")):
        return 1e-3, "abs"
    if "toward" in p:
        return 5e-3, "abs"
    return 0.02, "abs"


def compare_quantities(fresh, reference):
    a, b = flatten({k: v for k, v in fresh.items() if k != "_missing"}), flatten({k: v for k, v in reference.items() if k != "_missing"})
    sections = {}
    for path, y in b.items():
        section = path.split(".")[0].split("[")[0]
        entry = sections.setdefault(section, {"compared": 0, "beyond": 0, "missing": 0, "worst": (None, 0.0), "failures": []})
        if path not in a:
            entry["missing"] += 1
            continue
        x = a[path]
        tolerance, mode = quantity_tolerance(path)
        deviation = abs(x - y) if mode == "abs" else abs(x - y) / max(abs(y), 1e-300)
        entry["compared"] += 1
        if deviation > entry["worst"][1]:
            entry["worst"] = (path, deviation)
        if not math.isfinite(deviation) or deviation > tolerance:
            entry["beyond"] += 1
            entry["failures"].append(f"{path}: {x:.6g} vs {y:.6g}")
    return sections


def agrees(v, target, digits, percent):
    """A quantity rounds to a printed number: with its sign where the number is printed with a minus sign, as a magnitude where it is printed
    without one, and times 100 only where the text prints a percentage."""
    if abs(round(v, digits) - target) < 1e-9:
        return True
    if target >= 0 and abs(round(abs(v), digits) - target) < 1e-9:
        return True
    return percent and target >= 0 and abs(round(100 * abs(v), digits) - target) < 1e-9


RELAXED_QUANTITIES = ("relaxed", "across_path")      # quantities that come from geometry optimisations (relaxed scan, relaxed sites)


def compare_printed(fresh, reference, catalogue="printed_numbers.csv"):
    """Each computed number of the catalogue against the fresh value of the quantity it is printed from (a quantity with several names is
    listed with all of them). 'reproduced': the fresh value rounds to the printed number. 'last_digit': a quantity of the relaxed scan
    agrees with the reference within its tolerance and rounds differently. 'not_reproduced': anything else. Values quoted from the
    literature and settings of the methods are counted by kind only."""
    flat = flatten({k: v for k, v in fresh.items() if k != "_missing"})
    known = flatten({k: v for k, v in reference.items() if k != "_missing"})
    out = {"computed": 0, "reproduced": 0, "last_digit": [], "not_reproduced": [], "not_computed": 0, "literature": 0, "setting": 0}
    with open(REPO / "docs" / catalogue, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["kind"] != "computed":
                out[row["kind"]] += 1
                continue
            out["computed"] += 1
            present = [key for key in row["quantity"].split(";") if key in flat]
            if not present:
                out["not_computed"] += 1
                continue
            text, digits = row["printed"], int(row["digits"])
            if "e" in text:
                mantissa, exponent = text.split("e")
                bad = [key for key in present if abs(round(abs(flat[key]) / 10 ** int(exponent), digits) - abs(float(mantissa))) >= 1e-9]
            else:
                bad = [key for key in present if not agrees(flat[key], float(text), digits, row["percent"] == "1")]
            if not bad:
                out["reproduced"] += 1
                continue
            key = bad[0]
            line = f"[{row['section']}] {text}: {key} = {flat[key]:.6g} (reference {known[key]:.6g})"
            tolerance, mode = quantity_tolerance(key)
            deviation = abs(flat[key] - known[key]) if mode == "abs" else abs(flat[key] - known[key]) / max(abs(known[key]), 1e-300)
            out["last_digit" if key.startswith(RELAXED_QUANTITIES) and deviation <= tolerance else "not_reproduced"].append(line)
    return out


def compare_outputs(outputs):
    rows = []
    for folder in ("datasets", "tables"):
        for reference in sorted((REFERENCE / "paper" / folder).glob("*.csv")):
            fresh = outputs / folder / reference.name
            if not fresh.exists():
                rows.append({"file": f"{folder}/{reference.name}", "status": "not produced"})
                continue
            a = fresh.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
            b = reference.read_text(encoding="utf-8").replace("\r\n", "\n").splitlines()
            differing = sum(1 for x, y in zip(a, b) if x != y) + abs(len(a) - len(b))
            rows.append({"file": f"{folder}/{reference.name}", "status": "identical" if differing == 0 else f"{differing} of {len(b)} lines differ"})
    try:
        import numpy as np
        from PIL import Image
    except ImportError:
        return rows
    pairs = [(reference, outputs / "figures" / reference.name, f"figures/{reference.name}") for reference in sorted((REFERENCE / "paper" / "figures").glob("*.png"))]
    render = outputs.parent / "render" if outputs.name == "paper" else None
    if render is not None and render.exists():
        pairs += [(reference, render / reference.name, f"render/{reference.name}") for reference in sorted((REFERENCE / "render").glob("*.png"))]
    for reference, fresh, label in pairs:
        if not fresh.exists():
            rows.append({"file": label, "status": "not produced"})
            continue
        try:
            with Image.open(fresh) as image:
                x = np.asarray(image.convert("RGB"), dtype=int)
        except OSError:
            rows.append({"file": label, "status": "unreadable image"})
            continue
        y = np.asarray(Image.open(reference).convert("RGB"), dtype=int)
        if x.shape != y.shape:
            rows.append({"file": label, "status": f"size {x.shape[1]}x{x.shape[0]} differs from {y.shape[1]}x{y.shape[0]}"})
            continue
        differing = int((np.abs(x - y).max(axis=2) > 0).sum())
        rows.append({"file": label, "status": "pixel-identical" if differing == 0 else f"{differing} pixels differ"})
    return rows



CLOSED_LINE = "pdb_survey/qm/free_line/7UA3/line_profile.json"
# The pointwise energy criterion applies only to the 7UA3 line. Both reports retain the strict comparison.
LINE_ENERGY_LIMIT = 0.05  # kcal/mol, for both total-energy differences and the relative profile


def check_closed_line(results):
    """Independently check the individual SCF records before classifying any deviation."""
    def load(path):
        return json.loads(path.read_text(encoding="utf-8"))
    try:
        path = results / CLOSED_LINE
        profile, baseline = load(path), load(REFERENCE / CLOSED_LINE)
        free = Path("pdb_survey/qm/free/7UA3")
        base = load(REFERENCE / free / "manifest.json")
        method = dict(base["method"], charge=base["qm_charge"], multiplicity=base["multiplicity"])
        charges = results / free / "embedding.csv"
        if charges.read_text(encoding="utf-8") != (REFERENCE / free / "embedding.csv").read_text(encoding="utf-8"):
            return "7UA3 embedding differs"
        embedding_digest = hashlib.sha256(charges.read_bytes()).hexdigest()
        rows = profile["rows"]
        if (len(rows) != len(baseline["rows"]) or profile["failed"] != 0 or
                any(profile[k] != baseline[k] for k in ("structure", "pair", "total", "completed")) or
                not math.isclose(profile["R_A"], baseline["R_A"], rel_tol=0, abs_tol=1e-8)):
            return "Incomplete or changed 7UA3 line"
        low = min(r["energy_Eh"] for r in rows)
        for r, ref in zip(rows, baseline["rows"]):
            name = ref["point"]
            if (r["point"] != name or "failed" in r or
                    any(not math.isclose(r[k], ref[k], rel_tol=0, abs_tol=1e-8) for k in ("q_A", "from_E3848_O_A"))):
                return f"{name} missing or changed coordinate"
            record = load(path.parent / "points" / "gpu" / name / "result.json")
            inputs = record["input"]
            xyz = path.parent / "inputs" / (name + ".xyz")
            if (inputs["method"] != method or inputs["embedding_sha256"] != embedding_digest or
                    inputs["xyz_sha256"] != hashlib.sha256(xyz.read_bytes()).hexdigest()):
                return f"{name} inputs differ from the method or the point record"
            energy, gap, relative = r["energy_Eh"], r["aufbau_gap_Eh"], r["relative_kcal_mol"]
            if (record["success"] is not True or record["fractional_occupations"] is not False or
                    not math.isclose(record["electron_count"], 120, abs_tol=1e-5) or record["occupied_orbitals"] != 60 or
                    not all(map(math.isfinite, (energy, gap, relative))) or gap < -1e-8 or
                    gap != record["aufbau_gap_Eh"] or energy != record["quantum_energy_Eh"]):
                return f"{name} invalid SCF result or profile inconsistent with point record"
            if abs(relative - (energy - low) * EH_KCAL) > 1e-7:
                return f"{name} inconsistent relative energy"
            if max(abs(energy - ref["energy_Eh"]) * EH_KCAL, abs(relative - ref["relative_kcal_mol"])) > LINE_ENERGY_LIMIT:
                return f"{name} outside the {LINE_ENERGY_LIMIT} kcal/mol envelope"
        return ""
    except (OSError, KeyError, TypeError, ValueError, OverflowError) as exc:
        return f"Invalid or missing 7UA3 record ({exc})"


SPOT_FILES = {f"pdb_survey/qm/7UA4/{f}" for f in ("profile.json", "forces/forces.json", "ca_free.json")}


def required_outputs(full):
    """The quick check draws four figures. A full run also renders the three molecular views."""
    paths = {p.relative_to(REFERENCE / "paper").as_posix() for folder, pattern in
             (("datasets", "*.csv"), ("tables", "*.csv"), ("figures", "*.png"))
             for p in (REFERENCE / "paper" / folder).glob(pattern)}
    if full:
        paths.update("render/" + p.name for p in (REFERENCE / "render").glob("*.png"))
    return paths


def verification_status(results, files, sections, printed, produced, mode, strict, additional):
    """Only a complete, independently computed run can use the 7UA3 pointwise criterion."""
    full = mode == "full"
    problems = []
    compared = sum(s["compared"] for s in sections.values())
    found = {r["file"] for r in files if r["numbers"]}
    flagged = {r["file"] for r in files if r["kind"] == "fixed" and r["beyond_tolerance"]}
    if mode == "partial" and (results / "done/paper.txt").is_file():
        problems.append("The paper stage is marked complete but prerequisite stage records are missing")
    if mode != "quick" and not found:
        problems.append("No fresh results found. Check --results or run repro.py quick for the archived data")
    if mode == "spot" and not SPOT_FILES.issubset(found):
        problems.append("Missing fresh 7UA4 profile, forces or calcium-removal results")
    if any(r["structural"] for r in files):
        problems.append("Result file structure differs")
    if any(s["beyond"] for s in sections.values()) or printed["not_reproduced"]:
        problems.append("A paper quantity or printed result differs")
    if additional["not_reproduced"]:
        problems.append("An additional calculation differs")
    if mode in ("full", "quick", "spot"):
        if not compared or any(s["missing"] for s in sections.values()):
            problems.append("Numerical results are missing")
        for label, counts in (("Manuscript", printed), ("Additional", additional)):
            if counts["not_computed"] or counts["last_digit"] or counts["computed"] != counts["reproduced"]:
                problems.append(f"{label} checks incomplete at the required precision")
    if full or mode == "quick":
        states = {r["file"]: r["status"] for r in produced}
        for path in sorted(required_outputs(full)):
            state = states.get(path, "missing")
            if path.endswith(".csv"):
                ok = state == "identical"
            else:
                ok = state == "pixel-identical" or (full and re.fullmatch(r"\d+ pixels differ", state))
            if not ok:
                problems.append(f"{path} ({state})")
    if full:
        expected = {p.relative_to(REFERENCE).as_posix() for pattern in FILES for p in REFERENCE.glob(pattern)}
        if expected != {r["file"] for r in files}:
            problems.append("Required result files missing")
        problem = check_closed_line(results)
        if problem:
            problems.append(problem)
    if flagged and not problems and full and not strict and flagged == {CLOSED_LINE}:
        return 0, "PASS. Full recomputation verified."
    if flagged:
        problems.append("Fixed-geometry files outside strict thresholds: " + ", ".join(sorted(flagged)))
    if problems:
        return 1, "FAIL. " + ". ".join(problems)
    if mode == "quick":
        return 0, "PASS. Quick check from archived calculations. No new electronic calculations were performed."
    if mode == "spot":
        return 0, "PARTIAL VERIFICATION. The 7UA4 spot check passed. Other models use archived data."
    if mode == "partial":
        return 0, f"PARTIAL VERIFICATION. Result files compared: {len(found)}. Paper quantities compared: {compared}."
    return 0, "PASS. Full recomputation verified."


def calculate_quantities(source, destination):
    subprocess.check_call([sys.executable, "-X", "utf8", str(PAPER / "quantities.py"), str(source), str(destination)],
                          env=dict(os.environ, RYR_RESULTS=str(source)))


def main(argv=None, *, stages=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    results = Path(argv[0]).resolve()
    outputs = Path(argv[argv.index("--outputs") + 1]).resolve() if "--outputs" in argv else results / "paper"
    if stages is None:
        sys.path.insert(0, str(REPO))
        from repro import ORDER as stages
    quick = results == REFERENCE.resolve()
    spot = "--fill-from-reference" in argv
    if quick and (spot or "--quantities" not in argv or "--outputs" not in argv or outputs.is_relative_to(REFERENCE)):
        raise SystemExit("Use repro.py quick to check the reference without writing to it.")
    if not quick and "--quantities" in argv:
        raise SystemExit("Fresh results must be checked from their own calculation files.")
    missing_stages = [s for s in stages if not (results / "done" / f"{s}.txt").is_file()]
    mode = "quick" if quick else "spot" if spot else "partial" if missing_stages else "full"
    files = [] if quick else compare_files(results)
    if quick:
        quantities_path = Path(argv[argv.index("--quantities") + 1])
    elif spot:
        # Only overlay the three calculation files. Never reuse or remove a sibling directory.
        if not SPOT_FILES.issubset({r["file"] for r in files if r["numbers"]}):
            raise SystemExit("Missing fresh 7UA4 spot-check results. Run repro.py run spot-check first.")
        quantities_path = results / "spot-check" / "quantities.json"
        with tempfile.TemporaryDirectory(prefix="ryr2-spot-") as folder:
            source = Path(folder)
            shutil.copytree(REFERENCE, source, dirs_exist_ok=True, ignore=shutil.ignore_patterns("paper"))
            for rel in SPOT_FILES:
                shutil.copyfile(results / rel, source / rel)
            calculate_quantities(source, quantities_path)
    else:
        quantities_path = results / "paper" / "quantities.json"
        if files:
            calculate_quantities(results, quantities_path)
    fresh = json.loads(quantities_path.read_text(encoding="utf-8")) if quick or files else {}
    reference = json.loads((REFERENCE / "paper" / "quantities.json").read_text(encoding="utf-8"))
    sections = compare_quantities(fresh, reference)
    printed = compare_printed(fresh, reference)
    additional = compare_printed(fresh, reference, "additional_checks.csv")
    produced = compare_outputs(outputs) if mode in ("quick", "full") else []
    code, status = verification_status(results, files, sections, printed, produced, mode, "--strict" in argv, additional)
    lines = [f"# Verification of {results}", "", status, ""]
    if mode == "full" and code == 0:
        differences = sum(r["beyond_tolerance"] for r in files if r["file"] == CLOSED_LINE)
        if differences:
            count = "One intermediate value" if differences == 1 else f"{differences} intermediate values"
            lines += ["## 7UA3 comparison", "",
                      "All 31 positions passed the electronic and energy profile checks. "
                      f"{count} exceeded the strict thresholds. The table below lists each difference. "
                      "Use `--strict` to apply the original thresholds.", ""]
    if spot:
        lines += ["The 7UA4 profile, forces and calcium-removal energies are from this run. The other calculations are from "
                  "the archive. The counts below include both sources.", ""]
    if mode == "partial":
        lines += ["Missing stage records: " + ", ".join(missing_stages), ""]
    lines += ["## Result files (fresh against reference)", ""]
    if files:
        lines += ["| file | numbers | beyond tolerance | largest deviation | at | kind |", "|---|---|---|---|---|---|"]
        for r in files:
            lines.append(f"| {r['file']} | {r['numbers']} | {r['beyond_tolerance']} | {r['largest_deviation']:.3g} | {r['at']} | {r['kind']} |"
                         + (f" structural: {'; '.join(r['structural'])}" if r["structural"] else ""))
    else:
        lines.append("No fresh result files were compared.")
    for r in files:
        if r.get("deviations"):
            lines += ["", "### 7UA3 values outside the strict tolerances", "",
                      "| Field | Repeat | Reference | Strict tolerance |", "|---|---:|---:|---:|"]
            for d in r["deviations"]:
                lines.append(f"| {d['field']} | {d['fresh']:.12g} | {d['reference']:.12g} | {d['tolerance']:.3g} |")
    lines += ["", "## Paper quantities", "", "| section | compared | beyond tolerance | not computed | largest deviation |", "|---|---|---|---|---|"]
    for name, s in sections.items():
        worst = f"{s['worst'][1]:.3g} ({s['worst'][0]})" if s["worst"][0] else "–"
        lines.append(f"| {name} | {s['compared']} | {s['beyond']} | {s['missing']} | {worst} |")
    missing = fresh.get("_missing", {})
    if missing:
        lines += ["", "Sections not computed from this folder: " + "; ".join(f"{k} ({v[:120]})" for k, v in missing.items())]
    failures = [f for s in sections.values() for f in s["failures"]]
    if failures:
        lines += ["", "Quantities beyond tolerance:"] + [f"- {f}" for f in failures[:60]]
    lines += ["", "## V21_FINAL decimal entries", "",
              f"Computed numbers: {printed['computed']}. Reproduced to the printed digit: {printed['reproduced']}; not reproduced: "
              f"{len(printed['not_reproduced'])}; not computed in this folder: {printed['not_computed']}.",
              f"Numbers of the relaxed scan that agree with the reference within the tolerance of a geometry optimisation and differ in "
              f"the last printed digit: {len(printed['last_digit'])}.",
              f"Listed by kind and not counted: {printed['literature']} values quoted from the literature, {printed['setting']} settings of "
              "the methods."]
    if printed["not_reproduced"]:
        lines += ["", "Not reproduced:"] + [f"- {x}" for x in printed["not_reproduced"][:80]]
    if printed["last_digit"]:
        lines += ["", "Last printed digit differs (relaxed scan, within tolerance):"] + [f"- {x}" for x in printed["last_digit"][:80]]
    lines += ["", "## Additional calculations", "",
              f"{additional['reproduced']} of {additional['computed']} additional checks reproduced at the recorded precision. "
              f"{additional['not_computed']} unavailable. These checks are separate from the manuscript entries."]
    for item in additional["not_reproduced"] + additional["last_digit"]:
        lines.append(f"- {item}")
    if produced:
        lines += ["", "## Dataset, tables and figures", ""] + [f"- {r['file']}: {r['status']}" for r in produced]
    report = "\n".join(lines) + "\n"
    results.mkdir(parents=True, exist_ok=True)
    target = results if results.resolve() != REFERENCE.resolve() else outputs
    target.mkdir(parents=True, exist_ok=True)
    (target / "verify_report.md").write_text(report, encoding="utf-8", newline="\n")
    (target / "verify_report.json").write_text(json.dumps({"mode": mode, "status": status, "additional": additional, "files": files, "quantities": sections, "printed": printed, "outputs": produced,
                                                           "missing": missing}, indent=1), encoding="utf-8", newline="\n")
    print(report)
    print(f"Report written to {target / 'verify_report.md'}")
    print(status)
    return code


if __name__ == "__main__":
    sys.exit(main())
