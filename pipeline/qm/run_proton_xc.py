"""The proton scans of run_proton_scan.py repeated with another density functional: single points on the same frames and the same path points.

PBE0 is known to give proton-transfer barriers that are too low; a functional with range-separated exact exchange (wb97x) on the same path shows by
how much here.  The frames stay those relaxed with PBE0.

Usage: python run_proton_xc.py BACKEND THREADS PDB_ID XC R LAMBDA [R LAMBDA ...] [basis=def2-svp]
Restartable (every energy is cached).  Writes <PDB_ID>/closing/scan_<XC>/R<R>_L<lambda>.json: the points of the PBE0 scan with E_xc_kcal_mol added
(read by proton_levels.py with xc=<XC> as a correction along the path, E_xc - E_svp).
"""
import json
import sys

import numpy as np

import run_relax_water as rw
from ryr_repro.electronic import resource_owner

PDB, XC = sys.argv[3], sys.argv[4]
NUMBERS = [float(token) for token in sys.argv[5:] if "=" not in token]
FRAMES = list(zip(NUMBERS[0::2], NUMBERS[1::2]))
OPTIONS = dict(basis="def2-svp")
for token in sys.argv[5:]:
    if "=" in token:
        key, value = token.split("=", 1)
        OPTIONS[key] = type(OPTIONS[key])(value)


class Site(rw.Site):
    """The energy function of run_relax_water.py with the cache of every point kept per backend (a run may move between CPU and GPU)."""

    def quantum(self, xyz, method, gradient, tag):
        return super().quantum(xyz, method, gradient, tag + rw.BACKEND)


def main():
    model = rw.HERE / PDB
    manifest = json.loads((model / "manifest.json").read_text())
    lj = json.loads((model / "relax_lj.json").read_text())
    method = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"], basis=OPTIONS["basis"], xc=XC)
    source = model / "closing" / "scan"
    out = model / "closing" / f"scan_{XC}"
    out.mkdir(exist_ok=True)
    with resource_owner(rw.BACKEND, rw.THREADS):
        for target, lam in FRAMES:
            name = f"R{target:.2f}_L{lam:.2f}"
            if not (source / f"{name}.json").exists():
                print(PDB, XC, name, "no scan of this frame; skipped", flush=True)
                continue
            record = json.loads((source / f"{name}.json").read_text())
            elements, xyz = rw.read_xyz(source / f"{name}_frame.xyz")
            n_water = (len(elements) - 34) // 3
            site = Site(out / name, manifest, elements, method, lj, rw.SITE + list(range(34, len(elements))), [34 + 3 * k for k in range(n_water)])
            for k, point in enumerate(record["points"]):
                trial = xyz.copy()
                trial[33] = point["proton"]
                energy, _, seconds = site.quantum(trial, method, False, "xcE")
                point["E_xc_kcal_mol"] = energy + site.lennard_jones(trial)[0]
                print(PDB, XC, name, f"point {k + 1:2d}/{len(record['points'])}  H {point['H_to_E3922_A']:.2f} A from E3922, {point['H_to_E3848_A']:.2f} A from E3848  "
                      f"E({XC})={point['E_xc_kcal_mol']:.2f}  E(PBE0)={point['E_svp_kcal_mol']:.2f}  {seconds:.0f}s", flush=True)
            record.update(xc=XC, xc_basis=OPTIONS["basis"])
            (out / f"{name}.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
            e_xc = np.array([p["E_xc_kcal_mol"] for p in record["points"]])
            e_ref = np.array([p["E_svp_kcal_mol"] for p in record["points"]])
            inner = slice(2, len(e_xc) - 2)
            print(PDB, XC, name, f"SCANNED {len(e_xc)} points: highest point between the walls {e_xc[inner].max() - e_xc.min():.2f} kcal/mol above the lowest "
                  f"(PBE0 {e_ref[inner].max() - e_ref.min():.2f})", flush=True)
    print(PDB, XC, "FINISHED", " ".join(f"{r:.2f}/{l:.2f}" for r, l in FRAMES), flush=True)


if __name__ == "__main__":
    main()
