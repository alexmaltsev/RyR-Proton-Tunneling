"""Energy of the proton on the straight line between the two nearest carboxylate oxygens of E3848 and E3922 in a closed model without Ca2+
(inputs from line_points.py).  Same method, quantum region and point charges as run_free.py; all other atoms fixed.  The two positions
1.0 A from an oxygen and the middle of the line are computed first.  Each point is checkpointed; a point whose SCF does not pass the
checks of evaluate() is recorded as failed and the run goes on.

Usage: python run_free_line.py BACKEND THREADS OUT PDB_ID
Writes OUT/<PDB_ID>/line_profile.json after every point and OUT/<PDB_ID>/status.txt at the end.
"""
import json
import sys
from pathlib import Path

from ryr_repro.electronic import evaluate, resource_owner
from ryr_repro.io import EH_KCAL

BACKEND, THREADS, OUT, PDB = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]


def main():
    folder = OUT / PDB
    manifest = json.loads((folder / "line_manifest.json").read_text())
    method = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
    points = manifest["points"]
    R = manifest["R_A"]
    first = [min(range(len(points)), key=lambda k: abs(points[k]["from_E3848_O_A"] - target)) for target in (1.0, R - 1.0, R / 2)]
    order = first + [k for k in range(len(points)) if k not in first]
    rows = {}
    with resource_owner(BACKEND, THREADS):
        for k in order:
            point = points[k]
            row = {"point": point["point_id"], "q_A": point["q_A"], "from_E3848_O_A": point["from_E3848_O_A"]}
            try:
                result = evaluate({"xyz": point["xyz"], "embedding": manifest["embedding"], "method": method, "gradient_required": False},
                                  folder / "points" / BACKEND / point["point_id"], BACKEND, THREADS, 30000)
                row.update(energy_Eh=result["quantum_energy_Eh"], aufbau_gap_Eh=result["aufbau_gap_Eh"], elapsed_s=result.get("elapsed_s"))
                print(PDB, point["point_id"], f"q={point['q_A']:+.3f}", f"E={result['quantum_energy_Eh']:.8f}", f"gap={result['aufbau_gap_Eh']:.3f}",
                      f"{result.get('elapsed_s', 0):.0f}s", flush=True)
            except Exception as error:                                           # noqa: BLE001  (recorded; the other points are still computed)
                row.update(failed=f"{type(error).__name__}: {error}")
                print(PDB, point["point_id"], f"q={point['q_A']:+.3f}", "FAILED", row["failed"], flush=True)
            rows[k] = row
            done = [rows[i] for i in sorted(rows)]
            energies = [r["energy_Eh"] for r in done if "energy_Eh" in r]
            low = min(energies) if energies else None
            for r in done:
                if "energy_Eh" in r:
                    r["relative_kcal_mol"] = (r["energy_Eh"] - low) * EH_KCAL
            record = {"structure": PDB, "R_A": R, "pair": manifest["pair"], "backend": BACKEND, "completed": len(energies), "failed": len(done) - len(energies),
                      "total": len(points), "rows": done}
            (folder / "line_profile.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    (folder / "status.txt").write_text("COMPLETE\n", encoding="utf-8")
    print(PDB, "line profile written:", record["completed"], "of", record["total"], "points;", record["failed"], "failed", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        (OUT / PDB / "status.txt").write_text(f"FAILED: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
