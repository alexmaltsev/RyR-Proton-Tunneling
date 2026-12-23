"""Table of the relaxations with water molecules at Ca2+ (run_relax_water.py).

usage: python collect_relax_water.py
Writes relax_water_summary.json next to this file and prints one line per run. Energies are PBE0/def2-TZVP plus the Lennard-Jones term, in
kcal/mol, relative to the run started from the proton on the outer oxygen of E3922 (E3922_OE2_anti) of the same model."""
import os
import json
from pathlib import Path

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
MODELS = [("7U9Z", "human open")]
REFERENCE = "E3922_OE2_anti"


def flat(record):
    """Geometry entries may be stored at the top level or one level down."""
    merged = dict(record)
    for value in record.values():
        if isinstance(value, dict) and "proton_on" in value:
            merged.update(value)
    return merged


def load(folder):
    runs = {}
    if folder.exists():
        for path in sorted(folder.glob("*/relax.json")):
            runs[path.parent.name] = flat(json.loads(path.read_text(encoding="utf-8")))
    return runs


summary = []
for pdb, kind in MODELS:
    for setting in ("relax_water",):
        runs = load(HERE / pdb / setting)
        if REFERENCE not in runs:
            continue
        zero = runs[REFERENCE]["relaxed_energy_kcal_mol"]
        for label, r in runs.items():
            ligands = r.get("Ca_ligand_A", {})
            row = dict(model=pdb, kind=kind, setting="water" if setting == "relax_water" else "dry", start=label, waters=r.get("waters", 0),
                       converged=r.get("converged"), relative=r["relaxed_energy_kcal_mol"] - zero, proton_on=r.get("proton_on"), OH=r.get("OH_A"),
                       next_oxygen=r.get("proton_next_oxygen"), H_next=r.get("H_to_next_oxygen_A"), OO=r.get("OO_pair_A"),
                       coordination=r.get("coordination_number"), Ca_T4931=ligands.get("T4931_O"), Ca_moved=r.get("Ca_moved_A"))
            summary.append(row)
            number = lambda v: "   n/a" if v is None else f"{v:6.2f}"
            print(f"{pdb} {kind:13s} {row['setting']:5s} w{row['waters']} {label:16s} conv {str(row['converged']):5s} dE {row['relative']:+7.2f}  H on {str(row['proton_on']):10s}"
                  f"{number(row['OH'])} next {str(row['next_oxygen']):10s}{number(row['H_next'])}  O..O{number(row['OO'])}  CN {row['coordination']}  Ca-T4931{number(row['Ca_T4931'])}"
                  f"  Ca moved{number(row['Ca_moved'])}")
(HERE / "relax_water_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
