"""Quantum energies of the snapshot models written by prepare_snapshots.py (or of the deposited check written by check_deposited.py).

Usage: python -I run_snapshots.py OUT_FOLDER BACKEND(gpu|cpu) THREADS [STOP_AFTER_HOURS=0 (no limit)] [ONLY_PREFIX]
For every snapshot folder (OUT/<PDB>/<snapshot>/ with info.json): E(proton 1.0 A from the E3922 oxygen) and E(proton 1.0 A from the E3848
oxygen), PBE0/def2-TZVP, density fitting, grid level 3, SCF 1e-8, in the point charges of embedding.csv (ryr_repro.electronic.evaluate, the
driver of the paper's models), no gradient.  dE = E(E3848) - E(E3922) in kcal/mol.  Restartable (finished energies are checkpointed).
Order: the two structures alternate; inside a structure the snapshots are taken in a spread order (0, n/2, n/4, 3n/4, ...) so that a run
stopped early still covers all replicas and both strata.
"""
import json
from pathlib import Path
import sys
import time

from ryr_repro.electronic import evaluate, resource_owner
from ryr_repro.io import EH_KCAL

OUT, BACKEND, THREADS = Path(sys.argv[1]).resolve(), sys.argv[2], int(sys.argv[3])
STOP_H = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
ONLY = sys.argv[5] if len(sys.argv) > 5 else ""
METHOD = dict(xc="pbe0", basis="def2-tzvp", density_fit=True, grid_level=3, conv_tol=1e-08, max_cycle=120, level_shift=0.0, charge=1, multiplicity=1)


def spread(n):
    order, seen = [], set()
    denominator = 1
    while len(order) < n:
        for k in range(denominator):
            i = int(k * n / denominator)
            if i not in seen:
                seen.add(i); order.append(i)
        denominator *= 2
    return order


def main():
    started = time.time()
    per = {}
    for info in sorted(OUT.glob("*/*/info.json")):
        if info.parent.name.startswith(ONLY):
            per.setdefault(info.parent.parent.name, []).append(info.parent)
    queues = {k: [v[i] for i in spread(len(v))] for k, v in sorted(per.items())}
    order = []
    while any(queues.values()):
        for k in sorted(queues):
            if queues[k]:
                order.append(queues[k].pop(0))
    log = OUT / "run_log.txt"
    with resource_owner(BACKEND, THREADS):
        for folder in order:
            if (folder / f"energy_{BACKEND}.json").exists():
                continue
            if STOP_H and (time.time() - started) / 3600.0 > STOP_H:
                print("time limit reached", flush=True)
                break
            energies, seconds = {}, {}
            for state in ("E3922", "E3848"):
                point = {"xyz": str(folder / f"state_{state}.xyz"), "embedding": str(folder / "embedding.csv"), "method": METHOD, "gradient_required": False}
                t0 = time.time()
                result = evaluate(point, folder / f"{state}_{BACKEND}", BACKEND, THREADS, 30000)
                energies[state] = result["quantum_energy_Eh"]
                seconds[state] = time.time() - t0
            info = json.loads((folder / "info.json").read_text())
            record = dict(snapshot=folder.name, structure=folder.parent.name, E_E3922_Eh=energies["E3922"], E_E3848_Eh=energies["E3848"],
                          dE_kcal_mol=(energies["E3848"] - energies["E3922"]) * EH_KCAL, seconds=seconds, backend=BACKEND, threads=THREADS)
            (folder / f"energy_{BACKEND}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
            line = (f"{time.strftime('%Y-%m-%d %H:%M:%S')} {folder.name}: dE {record['dE_kcal_mol']:8.2f} kcal/mol; OO {info.get('OO_A', info.get('model_OO_A')):.2f} A; "
                    f"wet {info.get('wet', info.get('model_wet_hb'))}; QM waters {info.get('model_n_qm_waters')}; {seconds['E3922']:.0f}+{seconds['E3848']:.0f} s")
            print(line, flush=True)
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")


if __name__ == "__main__":
    main()
