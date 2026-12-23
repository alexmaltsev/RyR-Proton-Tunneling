"""Point-charge boundary test: dE (proton 1.0 A from either oxygen) with the paper's point charges against the two extended schemes.
Reference dE: forces/forces.json when it exists (models without a profile), else the profile points 1.0 A from either oxygen (profile.json),
the definitions of v15_values.force_change and two_state.  Usage: python -I compare_charges.py QM_ROOT OUT_ROOT"""
import json
from pathlib import Path
import sys

import numpy as np

EH_KCAL = 627.5094740631
root, out = Path(sys.argv[1]), Path(sys.argv[2])
order = ["7UA4", "7U9Z", "26IW", "26IT", "8UXI", "8RRS", "7VMO", "7VMP", "26IV"]


def reference(pdb):
    forces, profile = root / pdb / "forces" / "forces.json", root / pdb / "profile.json"
    values = {}
    if forces.exists():
        values["forces"] = json.loads(forces.read_text())["dE_kcal_mol"]
    if profile.exists():
        r = json.loads(profile.read_text()); d = np.array(r["profile"]); q, e = d[:, 0], d[:, 1]
        values["profile"] = float(e[np.argmin(abs(q + (r["R_A"] - 2.0)))] - e[np.argmin(abs(q - (r["R_A"] - 2.0)))])
    return values


rows, table = [], {}
for pdb in order:
    ref = reference(pdb)
    paper = ref.get("forces", ref.get("profile"))
    entry = {"paper": paper, "paper_sources": ref}
    for tag in ("rc", "z2"):
        path = out / tag / pdb / "deposited" / "energy_cpu.json"
        if path.exists():
            entry[tag] = json.loads(path.read_text())["dE_kcal_mol"]
    table[pdb] = entry
    cells = [f"{entry.get(t, float('nan')):8.2f}" for t in ("rc", "z2")]
    shifts = [f"{entry[t] - paper:+6.2f}" if t in entry else "   n/a" for t in ("rc", "z2")]
    print(f"{pdb:5s} paper {paper:8.2f} {ref} | RC {cells[0]} ({shifts[0]}) | Z2 {cells[1]} ({shifts[1]})")
done = [p for p in order if "rc" in table[p] and "z2" in table[p]]
if done:
    for t in ("rc", "z2"):
        d = np.array([table[p][t] - table[p]["paper"] for p in done])
        flips = [p for p in done if np.sign(table[p][t]) != np.sign(table[p]["paper"])]
        print(f"{t}: {len(done)} models; change {d.min():+.2f} to {d.max():+.2f} kcal/mol (mean {d.mean():+.2f}); |change|/|paper| max "
              f"{max(abs(table[p][t] - table[p]['paper']) / abs(table[p]['paper']) for p in done):.2f}; sign changes: {flips or 'none'}")
(out / "comparison.json").write_text(json.dumps(table, indent=1), encoding="utf-8", newline="\n")
