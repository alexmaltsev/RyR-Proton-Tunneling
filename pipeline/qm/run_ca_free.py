"""Ca2+-removal test on the deposited-geometry models built by prepare_native.py.

For each structure the proton is placed 1.0 A from the E3848-equivalent oxygen, 1.0 A from the E3922-equivalent
oxygen and at the midpoint (three points of the 33-point profile).  The Ca2+ atom is deleted from the quantum
region and its charge drops by 2; geometry, point charges and method are unchanged.  This is a fixed-geometry
(vertical) comparison, as in ca_trigger/ for 6JIY: it isolates the electrostatic effect of the bound ion.

Usage: python run_ca_free.py THREADS PDB_ID [PDB_ID ...]      (CPU; checkpointed per point)
Writes <PDB_ID>/ca_free.json.
"""
import os
import json
import sys
from pathlib import Path

from ryr_repro.electronic import evaluate, resource_owner

EH_KCAL = 627.5094740631
HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
THREADS = int(sys.argv[1])


def main():
    with resource_owner("cpu", THREADS):
        for pdb in sys.argv[2:]:
            folder = HERE / pdb
            manifest = json.loads((folder / "manifest.json").read_text())
            points = manifest["points"]
            reach = manifest["R_A"] - 2.0
            chosen = {label: min(range(len(points)), key=lambda k: abs(points[k]["q_A"] - target))
                      for label, target in (("E3848_side", -reach), ("E3922_side", reach), ("midpoint", 0.0))}
            rows = {}
            for label, k in chosen.items():
                point = points[k]
                lines = Path(point["xyz"]).read_text().splitlines()
                atoms = [line for line in lines[2:] if line.split()]
                kept = [line for line in atoms if line.split()[0] != "Ca"]
                assert len(atoms) - len(kept) == 1, "expected exactly one Ca atom in the quantum region"
                out = folder / "ca_free" / point["point_id"]
                out.mkdir(parents=True, exist_ok=True)
                xyz = out / "qm_without_calcium.xyz"
                xyz.write_text("\n".join([str(len(kept)), f"{pdb} native cluster with Ca2+ removed"] + kept) + "\n", newline="\n")
                method = dict(manifest["method"], charge=manifest["qm_charge"] - 2, multiplicity=manifest["multiplicity"])
                result = evaluate({"xyz": str(xyz), "embedding": manifest["embedding"], "method": method, "gradient_required": False},
                                  out, "cpu", THREADS, 30000)
                rows[label] = {"point": point["point_id"], "q_A": point["q_A"], "energy_without_Ca_Eh": result["quantum_energy_Eh"],
                               "aufbau_gap_Eh": result["aufbau_gap_Eh"], "elapsed_s": result["elapsed_s"]}
                record = {"structure": pdb, "R_A": manifest["R_A"], "rows": rows}
                if "E3848_side" in rows and "E3922_side" in rows:
                    record["dE_without_Ca_kcal_mol"] = (rows["E3848_side"]["energy_without_Ca_Eh"] - rows["E3922_side"]["energy_without_Ca_Eh"]) * EH_KCAL
                (folder / "ca_free.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
                print(pdb, label, point["point_id"], f"q={point['q_A']:+.3f}", f"E={result['quantum_energy_Eh']:.8f}", f"gap={result['aufbau_gap_Eh']:.3f}",
                      f"{result['elapsed_s']:.0f}s", record.get("dE_without_Ca_kcal_mol"), flush=True)
    (HERE / "ca_free_status.txt").write_text("COMPLETE\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        (HERE / "ca_free_status.txt").write_text(f"FAILED: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
