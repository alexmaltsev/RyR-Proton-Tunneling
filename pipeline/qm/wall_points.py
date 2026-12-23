"""The wall of the E3922 well: three more positions of the proton on the O...O line, 0.85, 0.80 and 0.75 A from the E3922 oxygen (the computed
profiles stop at 0.90 A), in the two profiles whose time to cross the paper reports: the model of 7UA4 (qm/7UA4) and the closed site of
7UA3 without Ca2+ (qm/free_line/7UA3).  Each new input is the input of the last
computed position (0.90 A from the E3922 oxygen) with only the proton moved along the line; the input file, the point charges and the method
are checked against the hashes and the method stored with that position.  Same evaluate() as every profile.  Nothing existing is changed:
inputs, points and wall.json are written to OUT/<name>.
Usage: python wall_points.py BACKEND THREADS OUT"""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from ryr_repro.electronic import evaluate, resource_owner
from ryr_repro.io import EH_KCAL

BACKEND, THREADS, OUT = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
QM = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
DISTANCES = (0.85, 0.80, 0.75)                                                   # from the E3922 oxygen


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    return [(l.split()[0], np.array(l.split()[1:4], float)) for l in lines[2:] if l.split()]


def profiles():
    """name, first and last input of the line, folder of the last result, energy of the last position (kcal/mol on the scale of the drawn
    profile), embedding, method."""
    model = json.loads((QM / "7UA4" / "manifest.json").read_text())
    stored = json.loads((QM / "7UA4" / "profile.json").read_text())["profile"]
    method = dict(model["method"], charge=model["qm_charge"], multiplicity=model["multiplicity"])
    yield dict(name="7UA4", first=model["points"][0]["xyz"], last=model["points"][-1]["xyz"], result=QM / "7UA4" / "points" / "q32",
               last_q=stored[-1][0], last_E=stored[-1][1], scale="relative (profile.json)", embedding=model["embedding"], method=method, R=model["R_A"])
    free = json.loads((QM / "free_line" / "7UA3" / "line_manifest.json").read_text())
    line = json.loads((QM / "free_line" / "7UA3" / "line_profile.json").read_text())
    rows = sorted((r for r in line["rows"] if "energy_Eh" in r), key=lambda r: r["q_A"])
    points = sorted(free["points"], key=lambda p: p["q_A"])
    yield dict(name="7UA3", first=points[0]["xyz"], last=points[-1]["xyz"], result=QM / "free_line" / "7UA3" / "points" / "gpu" / points[-1]["point_id"],
               last_q=rows[-1]["q_A"], last_E=rows[-1]["relative_kcal_mol"], scale="relative (line_profile.json)", embedding=free["embedding"],
               method=dict(free["method"], charge=free["qm_charge"], multiplicity=free["multiplicity"]), R=free["R_A"])


def main():
    jobs = []
    for p in profiles():
        stored = json.loads((Path(p["result"]) / "result.json").read_text())
        assert stored["input"]["xyz_sha256"] == sha(p["last"]), (p["name"], "input file differs from the stored one")
        assert stored["input"]["embedding_sha256"] == sha(p["embedding"]), (p["name"], "point charges differ")
        assert all(stored["input"]["method"][k] == v for k, v in p["method"].items()), (p["name"], "method differs")
        first, last = read_xyz(p["first"]), read_xyz(p["last"])
        h0, h1 = first[-1][1], last[-1][1]
        assert first[-1][0] == last[-1][0] == "H"
        unit = (h1 - h0) / np.linalg.norm(h1 - h0)                               # along the line, towards E3922
        oxygen = h1 + 0.90 * unit
        gap = min(np.linalg.norm(xyz - oxygen) for el, xyz in last[:-1] if el == "O")
        assert gap < 2e-3, (p["name"], "no oxygen 0.90 A beyond the last position", gap)
        q_check = p["R"] - 2 * 0.90
        assert abs(q_check - p["last_q"]) < 2e-3, (p["name"], q_check, p["last_q"])
        folder = OUT / p["name"]
        (folder / "inputs").mkdir(parents=True, exist_ok=True)
        for d in DISTANCES:
            xyz = oxygen - d * unit
            body = [f"{el} {x[0]:.10f} {x[1]:.10f} {x[2]:.10f}" for el, x in last[:-1]] + ["H %.10f %.10f %.10f" % tuple(xyz)]
            text = "\n".join([str(len(body)), f"{p['name']}: proton {d:.2f} A from the E3922 oxygen on the O...O line"] + body) + "\n"
            path = folder / "inputs" / f"w{d:.2f}.xyz"
            path.write_text(text, newline="\n")
            jobs.append(dict(profile=p, d=d, path=path, folder=folder, last_Eh=stored["quantum_energy_Eh"]))
    print(len(jobs), "positions;", ", ".join(sorted({j["profile"]["name"] for j in jobs})), flush=True)
    records = {}
    with resource_owner(BACKEND, THREADS):
        for job in jobs:
            p = job["profile"]
            result = evaluate({"xyz": str(job["path"]), "embedding": p["embedding"], "method": p["method"], "gradient_required": False},
                              job["folder"] / "points" / f"w{job['d']:.2f}", BACKEND, THREADS, 30000)
            energy = p["last_E"] + (result["quantum_energy_Eh"] - job["last_Eh"]) * EH_KCAL
            row = {"from_E3922_O_A": job["d"], "q_A": p["R"] - 2 * job["d"], "energy_Eh": result["quantum_energy_Eh"],
                   "energy_on_profile_scale_kcal_mol": energy, "aufbau_gap_Eh": result["aufbau_gap_Eh"], "elapsed_s": result.get("elapsed_s")}
            print(p["name"], f"{job['d']:.2f}", f"q={row['q_A']:+.3f}", f"E={energy:.3f}", f"(last position {p['last_E']:.3f})",
                  f"gap={result['aufbau_gap_Eh']:.3f}", f"{result.get('elapsed_s', 0):.0f}s", flush=True)
            record = records.setdefault(p["name"], {"profile": p["name"], "scale": p["scale"], "R_A": p["R"], "last_position": {"q_A": p["last_q"],
                                        "energy_kcal_mol": p["last_E"], "energy_Eh": job["last_Eh"]}, "rows": []})
            record["rows"].append(row)
            (job["folder"] / "wall.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    (OUT / "status.txt").write_text("COMPLETE\n", encoding="utf-8")
    print("done", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "status.txt").write_text(f"FAILED: {type(error).__name__}: {error}\n", encoding="utf-8")
        raise
