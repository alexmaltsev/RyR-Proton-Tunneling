"""Which glutamate holds the proton in a closed site without an ion: energies of the eight proton positions prepared by prepare_free.py.

dE = E(proton on E3848) - E(proton on E3922), each taken at its lowest of four positions (two oxygens, syn and anti); a positive
value means that the proton prefers E3922.  All other atoms and all point charges are identical in the eight calculations.

Usage: python run_free.py BACKEND THREADS PDB_ID [PDB_ID ...]      (checkpointed per calculation)
Writes free/<PDB_ID>/free.json and free/status.txt.
"""
import os
import json
import sys
from pathlib import Path

from ryr_repro.electronic import evaluate, resource_owner
from ryr_repro.io import EH_KCAL

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve() / "free"
BACKEND, THREADS = sys.argv[1], int(sys.argv[2])


def main():
    with resource_owner(BACKEND, THREADS):
        for pdb in sys.argv[3:]:
            folder = HERE / pdb
            manifest = json.loads((folder / "manifest.json").read_text())
            method = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
            rows = []
            for point in manifest["points"]:
                if point["nearest_point_charge_A"] < 1.0 or point["nearest_quantum_atom_A"] < 1.2:
                    rows.append(dict(point, skipped="too close to another atom"))
                    print(pdb, point["label"], "skipped (clash)", flush=True)
                    continue
                out = folder / "points" / BACKEND / point["label"]
                result = evaluate({"xyz": point["xyz"], "embedding": manifest["embedding"], "method": method, "gradient_required": False}, out, BACKEND, THREADS, 30000)
                rows.append(dict(point, energy_kcal_mol=result["quantum_energy_Eh"] * EH_KCAL, aufbau_gap_Eh=result.get("aufbau_gap_Eh")))
                print(pdb, point["label"], f"E={result['quantum_energy_Eh']:.8f}", f"{result['elapsed_s']:.0f}s", flush=True)
            done = [r for r in rows if "energy_kcal_mol" in r]
            low = min(r["energy_kcal_mol"] for r in done)
            for r in done:
                r["relative_kcal_mol"] = r["energy_kcal_mol"] - low
            best = {name: min((r for r in done if r["residue"] == name), key=lambda r: r["energy_kcal_mol"]) for name in ("E3848", "E3922")}
            record = {"structure": pdb, "OO_A": manifest["OO_A"], "definition": "dE = E(H on E3848) - E(H on E3922), lowest of the four positions on each residue",
                      "dE_kcal_mol": best["E3848"]["energy_kcal_mol"] - best["E3922"]["energy_kcal_mol"],
                      "best": {k: v["label"] for k, v in best.items()}, "rows": rows}
            (folder / "free.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
            print(pdb, f"dE = {record['dE_kcal_mol']:+.2f} kcal/mol  (best positions: {record['best']['E3848']}, {record['best']['E3922']})", flush=True)
    (HERE / "status.txt").write_text("COMPLETE\n", encoding="utf-8")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        (HERE / "status.txt").write_text(f"FAILED: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
