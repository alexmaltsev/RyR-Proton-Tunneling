"""Proton-transfer profile at the deposited geometry of other RyR2 entries (models from prepare_native.py).

Usage: python run_profile.py PDB_ID [PDB_ID ...]
Same method, embedding scheme and 33-point proton coordinate as the package's native 6JIY profile.
Checkpointed per point; safe to rerun. Writes <PDB_ID>/profile.json after every point.
"""
import os
import json
import sys
from pathlib import Path

import numpy as np

from ryr_repro.electronic import evaluate, resource_owner
from ryr_repro.io import EH_KCAL, save
from ryr_repro.scattering import MASSES, thermal

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
THREADS = 16


def summarize(folder, manifest, rows):
    rows = sorted(rows, key=lambda r: r["q_A"])
    q = np.array([r["q_A"] for r in rows]); e = np.array([r["energy_Eh"] for r in rows]) * EH_KCAL
    e = e - e.min()
    out = {"structure": manifest["structure"], "R_A": manifest["R_A"], "grip": manifest["grip"], "completed": len(rows),
           "total": len(manifest["points"]), "profile": np.column_stack([q, e]).tolist()}
    left, right = np.flatnonzero(q < 0), np.flatnonzero(q > 0)
    if len(left) and len(right):
        i, j = int(left[np.argmin(e[left])]), int(right[np.argmin(e[right])])
        out["A_side_minus_B_side_kcal_mol"] = float(e[i] - e[j])            # lowest point on each side of the midpoint
        complete = len(rows) == len(manifest["points"])
        a_is_well = 0 < i and e[i] < e[i - 1] and e[i] < e[i + 1]
        b_is_well = j < len(q) - 1 and e[j] < e[j - 1] and e[j] < e[j + 1]
        out.update(A_side_is_a_minimum=bool(a_is_well), B_side_is_a_minimum=bool(b_is_well))
        if complete and a_is_well and b_is_well:
            top = float(e[i:j + 1].max())
            out.update(barrier_from_A_kcal_mol=top - float(e[i]), barrier_from_B_kcal_mol=top - float(e[j]))
            start, end = (i, j) if e[i] >= e[j] else (j, i)                  # downhill direction
            segment = np.column_stack([q[min(i, j):max(i, j) + 1], e[min(i, j):max(i, j) + 1]])
            if start > end:
                segment = np.column_stack([-segment[::-1, 0], segment[::-1, 1]])
            segment[:, 1] -= segment[0, 1]
            res = {iso: thermal(segment, mass * 0.25, temperature=310.0) for iso, mass in MASSES.items()}
            out["downhill"] = {"from": "A (E3849-eq)" if start == i else "B (E3923-eq)", "barrier_kcal_mol": res["H"]["barrier_kcal_mol"],
                               "thermal_transmission_H": res["H"]["thermal_transmission"],
                               "below_barrier_fraction_H": res["H"]["below_barrier_fraction_of_transmitted_flux"],
                               "H_D_ratio": res["H"]["thermal_transmission"] / res["D"]["thermal_transmission"]}
    save(folder / "profile.json", out)
    return out


def main():
    with resource_owner("gpu", THREADS):
        for pdb in sys.argv[1:]:
            folder = HERE / pdb
            manifest = json.loads((folder / "manifest.json").read_text())
            method = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
            points = manifest["points"]
            first = [min(range(len(points)), key=lambda k: abs(points[k]["q_A"] - target)) for target in (-(manifest["R_A"] - 2.0), manifest["R_A"] - 2.0, 0.0)]
            order = first + [k for k in range(len(points)) if k not in first]
            rows = []
            for k in order:
                point = points[k]
                result = evaluate({"xyz": point["xyz"], "embedding": manifest["embedding"], "method": method, "gradient_required": False},
                                  folder / "points" / point["point_id"], "gpu", THREADS, 30000)
                rows.append({"point": point["point_id"], "q_A": point["q_A"], "energy_Eh": result["quantum_energy_Eh"], "aufbau_gap_Eh": result["aufbau_gap_Eh"]})
                out = summarize(folder, manifest, rows)
                print(pdb, f"{len(rows)}/{len(points)}", point["point_id"], f"q={point['q_A']:+.3f}", f"A-B so far {out.get('A_side_minus_B_side_kcal_mol')}", flush=True)
            (folder / "status.txt").write_text("COMPLETE\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        (HERE / "run_error.txt").write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
        raise
