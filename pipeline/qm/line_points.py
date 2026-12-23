"""Proton positions between the nearest carboxylate oxygens in a closed Ca2+-free site. In 7UA3 the two points at 1.0 A
from the oxygens replace two grid points within 0.01 A, leaving 31 distinct positions. The Ca2+-bound profiles use 33.
q = distance from the E3848 oxygen minus distance from the E3922 oxygen.
Prints, for each position, the nearest other quantum atom and the nearest point charge.  With 'write', the input files are written to
OUT/<ID>/inputs and a manifest to OUT/<ID>/line_manifest.json; nothing in the results folder is changed.
Usage: python line_points.py PDB_ID [write OUT]"""
import csv
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

pdb = sys.argv[1]
folder = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve() / "free" / pdb
manifest = json.loads((folder / "manifest.json").read_text())
atom_map = json.loads((folder / "atom_map.json").read_text())
pair = min(manifest["oxygen_pairs_A"], key=manifest["oxygen_pairs_A"].get)           # e.g. "OE2-OE1": E3848 oxygen, E3922 oxygen
name_a, name_b = pair.split("-")
res_a, res_b = manifest["site_residues"][:2]
lines = Path(manifest["points"][0]["xyz"]).read_text().splitlines()
atoms = [(l.split()[0], np.array(l.split()[1:4], float)) for l in lines[2:] if l.split()]
k = manifest["proton_local"]
assert atoms[k][0] == "H" and len(atoms) == manifest["n_qm_atoms"]
heavy = [a for i, a in enumerate(atoms) if i != k]                                    # the quantum atoms without the proton
index = {(a["resnum"], a["name"]): i for i, a in enumerate(a for a in atom_map)}
o_a, o_b = (np.array(atom_map[index[(res, name)]]["xyz"]) for res, name in ((res_a, name_a), (res_b, name_b)))
for (res, name), o in (((res_a, name_a), o_a), ((res_b, name_b), o_b)):               # the map and the input file agree
    assert min(np.linalg.norm(xyz - o) for el, xyz in heavy if el == "O") < 1e-3, (res, name)
R = float(np.linalg.norm(o_b - o_a))
assert abs(R - manifest["OO_A"]) < 1e-6
unit = (o_b - o_a) / R
grid = [x for x in np.linspace(0.9, R - 0.9, 31) if min(abs(x - 1.0), abs(x - (R - 1.0))) > 0.01]    # the grid of this site passes 0.0002 A from
from_a = sorted(grid + [1.0, R - 1.0])                                                                # the two 1.0 A positions, which replace it there
with open(folder / "embedding.csv", newline="") as handle:
    charges = list(csv.DictReader(handle))
cxyz = np.array([[float(r["x_A"]), float(r["y_A"]), float(r["z_A"])] for r in charges])
hxyz = np.array([xyz for _, xyz in heavy])
print(f"{pdb}: line from E{res_a} {name_a} to E{res_b} {name_b}, R = {R:.4f} A, {len(from_a)} positions")
print(" id     q/A   from A  nearest quantum atom (other than the two oxygens)      nearest point charge")
points = []
for n, x in enumerate(from_a):
    p = o_a + x * unit
    d_h = np.linalg.norm(hxyz - p, axis=1)
    others = [(d, i) for i, d in enumerate(d_h) if np.linalg.norm(hxyz[i] - o_a) > 1e-3 and np.linalg.norm(hxyz[i] - o_b) > 1e-3]
    d_q, i_q = min(others)
    d_c = np.linalg.norm(cxyz - p, axis=1)
    j = int(np.argmin(d_c))
    c = charges[j]
    print(f" q{n:02d} {2 * x - R:+7.3f} {x:6.3f}   {d_q:5.2f} A  {heavy[i_q][0]:2s}                                  "
          f"{d_c[j]:5.2f} A  {c['resname']}{c['resnum']} {c['atom_name']} ({float(c['charge_e']):+.2f})")
    points.append({"point_id": f"q{n:02d}", "q_A": float(2 * x - R), "from_E3848_O_A": float(x), "xyz": p.tolist(),
                   "nearest_quantum_atom_A": float(d_q), "nearest_point_charge_A": float(d_c[j])})
print("smallest distance to another quantum atom: %.2f A; to a point charge: %.2f A" % (min(p["nearest_quantum_atom_A"] for p in points),
                                                                                         min(p["nearest_point_charge_A"] for p in points)))
if len(sys.argv) > 3 and sys.argv[2] == "write":
    out = Path(sys.argv[3]) / pdb
    (out / "inputs").mkdir(parents=True, exist_ok=True)
    for point in points:
        body = [f"{el} {xyz[0]:.10f} {xyz[1]:.10f} {xyz[2]:.10f}" for el, xyz in heavy] + ["H %.10f %.10f %.10f" % tuple(point["xyz"])]
        text = "\n".join([str(len(body)), f"{pdb} closed site without Ca2+; proton on the O...O line; q={point['q_A']:.8f} A; R={R:.10f} A"] + body) + "\n"
        path = out / "inputs" / f"{point['point_id']}.xyz"
        path.write_text(text, newline="\n")
        point["xyz"] = str(path)
        point["xyz_sha256"] = hashlib.sha256(text.encode()).hexdigest()
    record = {"structure": pdb, "R_A": R, "pair": {"E3848": name_a, "E3922": name_b}, "n_qm_atoms": manifest["n_qm_atoms"],
              "qm_charge": manifest["qm_charge"], "multiplicity": manifest["multiplicity"], "method": manifest["method"],
              "embedding": manifest["embedding"], "source_manifest": str(folder / "manifest.json"), "points": points}
    (out / "line_manifest.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
    print("written", out)
