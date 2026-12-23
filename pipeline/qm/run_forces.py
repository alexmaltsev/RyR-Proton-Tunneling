"""Force change when the proton moves from E3922 to E3848, at the deposited geometry of a model built by prepare_native.py.

Two gradient calculations per structure: the proton 1.0 A from the E3848-equivalent oxygen and 1.0 A from the
E3922-equivalent oxygen (the two end points of the 33-point profile); every other atom and all point charges are
identical.  Force change on each quantum atom:

    dF = F(proton on E3848) - F(proton on E3922) = -(g_E3848 - g_E3922)      [kcal/mol/A]

This is a vertical (fixed-geometry) comparison; nothing is relaxed.

Usage: python run_forces.py BACKEND THREADS PDB_ID [PDB_ID ...]      (checkpointed per calculation; safe to rerun)
Writes <PDB_ID>/forces/forces.json.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np

from ryr_repro.electronic import evaluate, resource_owner
from ryr_repro.io import BOHR_A, EH_KCAL

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
BACKEND, THREADS = sys.argv[1], int(sys.argv[2])


def main():
    with resource_owner(BACKEND, THREADS):
        for pdb in sys.argv[3:]:
            folder = HERE / pdb
            manifest = json.loads((folder / "manifest.json").read_text())
            atoms = json.loads((folder / "atom_map.json").read_text())
            points = manifest["points"]
            reach = manifest["R_A"] - 2.0
            method = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
            gradient, energy = {}, {}
            for label, target in (("E3848", -reach), ("E3922", reach)):
                point = min(points, key=lambda p: abs(p["q_A"] - target))
                out = folder / "forces" / f"proton_on_{label}"
                result = evaluate({"xyz": point["xyz"], "embedding": manifest["embedding"], "method": method, "gradient_required": True}, out, BACKEND, THREADS, 30000)
                with np.load(out / "gradients.npz", allow_pickle=False) as data:
                    gradient[label] = data["qm_gradient"].copy() * EH_KCAL / BOHR_A
                energy[label] = result["quantum_energy_Eh"] * EH_KCAL
                print(pdb, label, point["point_id"], f"q={point['q_A']:+.3f}", f"E={result['quantum_energy_Eh']:.8f}", f"{result['elapsed_s']:.0f}s", flush=True)
            delta = -(gradient["E3848"] - gradient["E3922"])
            rows = [{"index": i, "resnum": a["resnum"], "name": a["name"], "element": a["element"], "xyz_A": a["xyz"],
                     "dF_kcal_mol_A": delta[i].tolist(), "dF_norm_kcal_mol_A": float(np.linalg.norm(delta[i]))} for i, a in enumerate(atoms)]
            record = {"structure": pdb, "R_A": manifest["R_A"], "definition": "F(proton on E3848) - F(proton on E3922), all other atoms fixed",
                      "dE_kcal_mol": energy["E3848"] - energy["E3922"], "donor_oxygen": manifest["donor"]["name"], "acceptor_oxygen": manifest["acceptor"]["name"],
                      "site_residues": manifest["site_residues"], "atoms": rows}
            (folder / "forces" / "forces.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
            top = sorted(rows, key=lambda r: -r["dF_norm_kcal_mol_A"])[:6]
            print(pdb, "largest force changes:", ", ".join(f"{r['resnum']}:{r['name']} {r['dF_norm_kcal_mol_A']:.1f}" for r in top), flush=True)
    (HERE / "forces_status.txt").write_text("COMPLETE\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        (HERE / "forces_status.txt").write_text(f"FAILED: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
