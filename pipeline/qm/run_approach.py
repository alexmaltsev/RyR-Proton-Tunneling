"""Approach scan: proton-transfer profile against the O...O distance in a deposited-geometry model (default 26IW).

The model is the one built by prepare_native.py (frozen surroundings, same point charges and method as the profile).
The E3848-equivalent side chain (quantum atoms 0-9: CB, its hydrogens, CG, its hydrogens, CD, OE1, OE2, link H) is
shifted rigidly along the line that joins the two carboxylate oxygens, away from the E3922-equivalent side chain,
to set the O...O distance; nothing else moves.  This mimics the last part of the closure of E3848 onto the
Ca2+-bound E3922.  The proton is stepped along the straight line between the two oxygens: every 0.10 A on the
E3848 half and every 0.05 A on the E3922 half, where a shallow well may sit.
Rigid shifts, nothing relaxed: the trend of the barrier with distance is the reliable part.

Usage: python run_approach.py [PDB_ID]        (GPU; checkpointed per point; safe to rerun)
Writes <PDB_ID>/approach/results.json and <PDB_ID>/approach/status.txt.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np

from ryr_repro.electronic import evaluate, resource_owner
from ryr_repro.io import EH_KCAL, save

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
PDB = sys.argv[1] if len(sys.argv) > 1 else "26IW"
OUT = HERE / PDB / "approach"
THREADS = 16
DISTANCES = [2.9, 3.0, 2.8, 3.1, 2.7]
SIDE_CHAIN_A = list(range(10))


def main():
    manifest = json.loads((HERE / PDB / "manifest.json").read_text())
    points = manifest["points"]
    middle = min(points, key=lambda p: abs(p["q_A"]))
    rows = [line.split() for line in Path(middle["xyz"]).read_text().splitlines()[2:] if line.split()]
    elements = [row[0] for row in rows]
    base = np.array([[float(v) for v in row[1:4]] for row in rows])
    oxygen_a, oxygen_b, proton = manifest["donor"]["local_index"], manifest["acceptor"]["local_index"], manifest["proton_local"]
    calcium = elements.index("Ca")
    assert elements[oxygen_a] == "O" and elements[oxygen_b] == "O" and elements[proton] == "H" and oxygen_a in SIDE_CHAIN_A and oxygen_b not in SIDE_CHAIN_A
    axis = base[oxygen_b] - base[oxygen_a]
    native = float(np.linalg.norm(axis)); axis /= native
    assert abs(native - manifest["R_A"]) < 1e-6
    method = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
    OUT.mkdir(parents=True, exist_ok=True)
    results = {"structure": PDB, "native_OO_A": native, "moved_atoms": SIDE_CHAIN_A, "distances": {}}
    with resource_owner("gpu", THREADS):
        for distance in DISTANCES:
            frame = base.copy()
            frame[SIDE_CHAIN_A] -= (distance - native) * axis
            entry = {"OO_A": float(np.linalg.norm(frame[oxygen_b] - frame[oxygen_a])),
                     "Ca_O_A": {"E3848": float(np.linalg.norm(frame[calcium] - frame[oxygen_a])), "E3922": float(np.linalg.norm(frame[calcium] - frame[oxygen_b]))},
                     "rows": []}
            first = np.arange(0.90, distance / 2 - 1e-9, 0.10)
            second = np.arange(first[-1] + 0.05, distance - 0.899, 0.05)
            for r in np.round(np.concatenate([first, second]), 3):
                x = frame.copy()
                x[proton] = frame[oxygen_a] + r * axis
                folder = OUT / "points" / f"d{distance:.2f}" / f"r{r:.2f}"
                folder.mkdir(parents=True, exist_ok=True)
                xyz = folder / "qm.xyz"
                xyz.write_text("\n".join([str(len(elements)), f"{PDB} cluster, O...O {distance:.2f} A, r(O_E3848-H) {r:.2f} A"] +
                                         [f"{e} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for e, p in zip(elements, x)]) + "\n", newline="\n")
                result = evaluate({"xyz": str(xyz), "embedding": manifest["embedding"], "method": method, "gradient_required": False}, folder, "gpu", THREADS, 30000)
                entry["rows"].append({"r_E3848_O_H_A": float(r), "q_A": 2 * float(r) - distance, "energy_kcal_mol": result["quantum_energy_Eh"] * EH_KCAL,
                                      "aufbau_gap_Eh": result["aufbau_gap_Eh"]})
                results["distances"][f"{distance:.2f}"] = entry
                save(OUT / "results.json", results)
                print(f"d={distance:.2f} r={r:.2f} q={2 * r - distance:+.2f} E={entry['rows'][-1]['energy_kcal_mol'] - min(row['energy_kcal_mol'] for row in entry['rows']):+.2f}", flush=True)
    (OUT / "status.txt").write_text("COMPLETE\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "status.txt").write_text(f"FAILED: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
