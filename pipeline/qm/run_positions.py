"""Where does the proton sit in a Ca2+-bound model when every carboxylate oxygen is allowed?

The profiles of run_profile.py move the proton only along the line between the two oxygens of the hydrogen-bonded pair.  Here the proton is placed
on each of the four carboxylate oxygens of E3848 and E3922 in turn, 1.0 A from the oxygen in the plane of the carboxylate with a C-O-H angle of
110 degrees, in the syn and in the anti position (the eight positions of prepare_free.py), in the model built by prepare_native.py: same quantum
region (34 atoms, charge +1), same point charges, same method, no atom moved.  The two end positions of the profile (proton 1.0 A from either
oxygen of the pair, on the line between them) are computed again for comparison.

Usage: python run_positions.py THREADS PDB_ID [PDB_ID ...]        (CPU; checkpointed per position)
Writes <PDB_ID>/positions.json.
"""
import os
import csv
import json
import sys
from pathlib import Path

import numpy as np

from ryr_repro.electronic import evaluate, resource_owner

EH_KCAL = 627.5094740631
HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
THREADS = int(sys.argv[1])
# order of the quantum atoms written by prepare_native.py: each glutamate CB HB2 HB3 CG HG2 HG3 CD OE1 OE2 HCAP
OFFSET = {"E3848": 0, "E3922": 10}
CD, OE = 6, {"OE1": 7, "OE2": 8}


def unit(vector):
    return vector / np.linalg.norm(vector)


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    rows = [line.split() for line in lines[2:] if line.split()]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])


def write_xyz(path, elements, xyz, comment):
    Path(path).write_text("\n".join([str(len(elements)), comment] + [f"{e} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for e, p in zip(elements, xyz)]) + "\n", newline="\n")


def main():
    with resource_owner("cpu", THREADS):
        for pdb in sys.argv[2:]:
            folder = HERE / pdb
            manifest = json.loads((folder / "manifest.json").read_text())
            method = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
            points = manifest["points"]
            elements, base = read_xyz(points[0]["xyz"])
            proton = manifest["proton_local"]
            assert len(elements) == 34 and elements[proton] == "H" and elements[32] == "Ca", (len(elements), elements[proton], elements[32])
            for name, offset in OFFSET.items():
                assert [elements[offset + k] for k in (CD, 7, 8)] == ["C", "O", "O"], name
            assert {manifest["donor"]["local_index"], manifest["acceptor"]["local_index"]} <= {7, 8, 17, 18}
            with open(manifest["embedding"], newline="") as handle:
                charges = np.array([[float(r["x_A"]), float(r["y_A"]), float(r["z_A"])] for r in csv.DictReader(handle)])
            (folder / "positions" / "inputs").mkdir(parents=True, exist_ok=True)
            todo = []
            for name, offset in OFFSET.items():
                carbon = base[offset + CD]
                for oxygen_name, other_name in (("OE1", "OE2"), ("OE2", "OE1")):
                    index = offset + OE[oxygen_name]
                    oxygen, partner = base[index], base[offset + OE[other_name]]
                    along = unit(carbon - oxygen)
                    inplane = unit((partner - carbon) - ((partner - carbon) @ along) * along)
                    for conformer, sign in (("syn", 1.0), ("anti", -1.0)):
                        position = oxygen + 1.0 * (np.cos(np.radians(110.0)) * along + sign * np.sin(np.radians(110.0)) * inplane)
                        todo.append((f"{name}_{oxygen_name}_{conformer}", name, index, position))
            reach = manifest["R_A"] - 2.0
            for label, target in (("pair_E3848", -reach), ("pair_E3922", reach)):
                k = min(range(len(points)), key=lambda i: abs(points[i]["q_A"] - target))
                _, xyz = read_xyz(points[k]["xyz"])
                side = "E3848" if label.endswith("E3848") else "E3922"
                index = min((7, 8, 17, 18), key=lambda i: np.linalg.norm(xyz[proton] - base[i]))
                todo.append((label, side, index, xyz[proton]))
            rows = []
            for label, residue, index, position in todo:
                xyz = base.copy()
                xyz[proton] = position
                others = [i for i in range(len(elements)) if i not in (proton, index)]
                near_qm = float(min(np.linalg.norm(xyz[i] - position) for i in others))
                near_mm = float(np.min(np.linalg.norm(charges - position, axis=1)))
                row = dict(label=label, residue=residue, oxygen_local=index, oxygen_to_Ca_A=float(np.linalg.norm(base[index] - base[32])),
                           proton_to_Ca_A=float(np.linalg.norm(position - base[32])), nearest_quantum_atom_A=near_qm, nearest_point_charge_A=near_mm)
                if near_mm < 1.0 or near_qm < 1.2:
                    rows.append(dict(row, skipped="too close to another atom"))
                    print(pdb, label, "skipped (clash)", flush=True)
                    continue
                path = folder / "positions" / "inputs" / f"{label}.xyz"
                write_xyz(path, elements, xyz, f"{pdb} Ca2+-bound model; proton on {label}")
                result = evaluate({"xyz": str(path), "embedding": manifest["embedding"], "method": method, "gradient_required": False},
                                  folder / "positions" / label, "cpu", THREADS, 30000)
                rows.append(dict(row, energy_kcal_mol=result["quantum_energy_Eh"] * EH_KCAL, aufbau_gap_Eh=result.get("aufbau_gap_Eh")))
                print(pdb, label, f"E={result['quantum_energy_Eh']:.8f}", f"{result['elapsed_s']:.0f}s", flush=True)
                done = [r for r in rows if "energy_kcal_mol" in r]
                low = min(r["energy_kcal_mol"] for r in done)
                for r in done:
                    r["relative_kcal_mol"] = r["energy_kcal_mol"] - low
                (folder / "positions.json").write_text(json.dumps({"structure": pdb, "R_A": manifest["R_A"], "complete": len(rows) == len(todo), "rows": rows},
                                                                  indent=1), encoding="utf-8", newline="\n")
            done = sorted((r for r in rows if "energy_kcal_mol" in r), key=lambda r: r["relative_kcal_mol"])
            print(pdb, "positions:", "  ".join(f"{r['label']} {r['relative_kcal_mol']:.1f}" for r in done), flush=True)


if __name__ == "__main__":
    main()
