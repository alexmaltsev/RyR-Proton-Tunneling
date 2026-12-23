"""Lennard-Jones parameters for the relaxation test (run_relax.py): the quantum atoms that move and every atom of the point-charge environment.

The single-point models hold the environment as point charges only.  When quantum atoms are allowed to move, they also need the repulsion and
dispersion of the environment atoms, otherwise an oxygen can slide into a positive point charge.  The parameters are those of AMBER ff14SB
(and of the Ca2+ ion of the force field) for the atom types of the deposited residues; combination by the Lorentz-Berthelot rules in run_relax.py.

Usage: python prepare_relax.py PDB_ID [PDB_ID ...]          (the environment with OpenMM, i.e. .venv)
Writes <PDB_ID>/relax_lj.json.
"""
import os
import csv
import json
import sys
from pathlib import Path

from openmm.app import ForceField
from openmm.app.forcefield import NonbondedGenerator

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
FF = ForceField("amber14-all.xml", "amber14/tip3p.xml")
PARAMS = [g for g in FF.getGenerators() if isinstance(g, NonbondedGenerator)][0].params.paramsForType
# quantum atoms in the order written by prepare_native.py: each glutamate CB HB2 HB3 CG HG2 HG3 CD OE1 OE2 HCAP; 32 = Ca; 33 = proton
GLU_NAMES = ["CB", "HB2", "HB3", "CG", "HG2", "HG3", "CD", "OE1", "OE2"]


def lj(template, atom):
    kind = next(a.type for a in FF._templates[template].atoms if a.name == atom)
    return [PARAMS[kind]["sigma"], PARAMS[kind]["epsilon"]]


for pdb in sys.argv[1:]:
    folder = HERE / pdb
    manifest = json.loads((folder / "manifest.json").read_text())
    with open(manifest["embedding"], newline="") as handle:
        rows = list(csv.DictReader(handle))
    mm, missing = [], []
    for row in rows:
        template = "HIE" if row["resname"] == "HIS" else row["resname"]
        try:
            mm.append(lj(template, row["atom_name"]))
        except (KeyError, StopIteration):
            missing.append((row["resname"], row["atom_name"]))
            mm.append([0.0, 0.0])
    if missing:
        raise RuntimeError(f"{pdb}: no parameters for {sorted(set(missing))}")
    qm = {}
    for offset in (0, 10):
        for k, name in enumerate(GLU_NAMES):
            qm[offset + k] = lj("GLU", name)
    qm[32] = lj("CA", "CA")
    qm[33] = [0.1, 0.0]                                              # the proton has no Lennard-Jones term, as in the force field
    (folder / "relax_lj.json").write_text(json.dumps({"structure": pdb, "units": "sigma nm, epsilon kJ/mol", "mm": mm, "qm": qm}), encoding="utf-8")
    print(pdb, len(mm), "environment atoms;", sum(1 for s, e in mm if e == 0.0), "without a Lennard-Jones term")
