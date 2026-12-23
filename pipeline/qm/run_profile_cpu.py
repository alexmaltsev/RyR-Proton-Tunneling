"""Proton-transfer profile at the deposited geometry of a model from prepare_native.py, on the CPU and in parts.

The same 33 points and method as run_profile.py (which runs on the GPU).  The points can be shared between several processes:

    python run_profile_cpu.py THREADS PDB_ID PART OF      evaluates the points whose position in the run order has remainder PART modulo OF
    python run_profile_cpu.py THREADS PDB_ID collect      reads the finished points and writes <PDB_ID>/profile.json and status.txt

Each point is checkpointed in <PDB_ID>/points_cpu/<point>; finished points are not recomputed.
"""
import os
import json
import sys
from pathlib import Path

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
sys.path.insert(0, str(HERE))
import run_profile as R  # noqa: E402
from ryr_repro.electronic import evaluate, resource_owner  # noqa: E402

THREADS, PDB = int(sys.argv[1]), sys.argv[2]
COLLECT = sys.argv[3] == "collect"
PART, OF = (0, 1) if COLLECT else (int(sys.argv[3]), int(sys.argv[4]))


def main():
    folder = HERE / PDB
    manifest = json.loads((folder / "manifest.json").read_text())
    method = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
    points = manifest["points"]
    first = [min(range(len(points)), key=lambda k: abs(points[k]["q_A"] - target)) for target in (-(manifest["R_A"] - 2.0), manifest["R_A"] - 2.0, 0.0)]
    order = first + [k for k in range(len(points)) if k not in first]
    rows = []
    with resource_owner("cpu", THREADS):
        for position, k in enumerate(order):
            point = points[k]
            out = folder / "points_cpu" / point["point_id"]
            if COLLECT and not (out / "result.json").exists():
                raise SystemExit(f"point {point['point_id']} is not finished")
            if not COLLECT and position % OF != PART:
                continue
            result = evaluate({"xyz": point["xyz"], "embedding": manifest["embedding"], "method": method, "gradient_required": False}, out, "cpu", THREADS, 30000)
            rows.append({"point": point["point_id"], "q_A": point["q_A"], "energy_Eh": result["quantum_energy_Eh"], "aufbau_gap_Eh": result["aufbau_gap_Eh"]})
            if not COLLECT:
                print(PDB, f"part {PART}/{OF}", point["point_id"], f"q={point['q_A']:+.3f}", f"E={result['quantum_energy_Eh']:.8f}", f"{result['elapsed_s']:.0f}s", flush=True)
    if COLLECT:
        out = R.summarize(folder, manifest, rows)
        (folder / "status.txt").write_text("COMPLETE\n", encoding="utf-8")
        print(PDB, "profile written:", {k: out[k] for k in out if k in ("A_side_minus_B_side_kcal_mol", "R_A", "completed", "total")}, flush=True)


if __name__ == "__main__":
    main()
