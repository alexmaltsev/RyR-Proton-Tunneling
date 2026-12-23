"""Potential of the proton between the two bridging oxygens with every other atom frozen, in frames of the closing scan.

For an O...O distance R the closing scan (run_closing.py) gives two relaxed frames: lambda = 0, relaxed with the proton on E3922, and lambda = 1,
relaxed with the proton on E3848.  Frames in between are linear interpolations of the positions of all atoms but the proton (the O...O distance
is restored to R by moving the two bridging oxygens along their line).  In each frame the proton is moved along a path between the two oxygens:
evenly spaced along the O...O line from WALL A from the oxygen of E3922 to WALL A from the oxygen of E3848, with a sideways offset that passes
through the relaxed proton position of the lambda = 0 frame and of the lambda = 1 frame (interpolated linearly along the line between the two,
constant outside; expressed in axes attached to the oxygens and to the carboxyl carbon of E3922, so that it moves with the frame).
If only one of the two frames exists for R, only that frame is scanned (its own sideways offset).

Usage: python run_proton_scan.py BACKEND THREADS PDB_ID R [R ...] [frames=0,0.5,1] [spacing=0.075] [wall=0.80] [basis=svp] [every=1]
       basis=svp: PBE0/def2-SVP at every point.  basis=tzvp: PBE0/def2-TZVP at every `every`-th point (and at the two ends) in addition.
       Restartable (every energy is cached); a finished frame is extended when called again with basis=tzvp.
Writes <PDB_ID>/closing/scan/R<R>_L<lambda>.json.
"""
import json
import sys

import numpy as np

import run_relax_water as rw
from ryr_repro.electronic import resource_owner

PDB = sys.argv[3]
DISTANCES = [float(token) for token in sys.argv[4:] if "=" not in token]
OPTIONS = dict(frames="0,0.5,1", spacing=0.075, wall=0.80, basis="svp", every=1)
for token in sys.argv[4:]:
    if "=" in token:
        key, value = token.split("=", 1)
        OPTIONS[key] = type(OPTIONS[key])(value)
CARBON = 16                                                             # carboxyl carbon of E3922: fixes the orientation of the sideways axes

class Site(rw.Site):
    """The energy function of run_relax_water.py with the cache of every point kept per backend (a run may move between CPU and GPU)."""

    def quantum(self, xyz, method, gradient, tag):
        return super().quantum(xyz, method, gradient, tag + rw.BACKEND)


def axes(xyz, a, d):
    """Origin at the oxygen of E3922; e1 along the O...O line towards E3848; e2 towards the carboxyl carbon of E3922, perpendicular to e1."""
    e1 = rw.unit(xyz[a] - xyz[d])
    side = xyz[CARBON] - xyz[d]
    e2 = rw.unit(side - np.dot(side, e1) * e1)
    return xyz[d], e1, e2, np.cross(e1, e2)


def local(xyz, a, d):
    origin, e1, e2, e3 = axes(xyz, a, d)
    v = xyz[33] - origin
    return np.array([np.dot(v, e1), np.dot(v, e2), np.dot(v, e3)])


def frame(lam, frame_d, frame_a, a, d, target):
    """Heavy-atom frame at lambda (proton left where the interpolation puts it; it is replaced along the path)."""
    if frame_d is None or frame_a is None:
        return (frame_a if frame_d is None else frame_d).copy()
    xyz = (1.0 - lam) * frame_d + lam * frame_a
    shift = 0.5 * (target - np.linalg.norm(xyz[a] - xyz[d])) * rw.unit(xyz[a] - xyz[d])
    xyz[a] += shift
    xyz[d] -= shift
    return xyz


def main():
    model = rw.HERE / PDB
    manifest = json.loads((model / "manifest.json").read_text())
    lj = json.loads((model / "relax_lj.json").read_text())
    final = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
    small = dict(final, basis="def2-svp")
    closing = model / "closing"
    pair = json.loads((closing / "pair.json").read_text())
    a, d = pair["E3848_oxygen"], pair["E3922_oxygen"]
    out = closing / "scan"
    out.mkdir(exist_ok=True)
    lambdas = [float(v) for v in OPTIONS["frames"].split(",")]
    with resource_owner(rw.BACKEND, rw.THREADS):
        for target in DISTANCES:
            frames, kept = {}, {}
            for branch in ("E3922", "E3848"):
                folder = closing / f"{branch}_R{target:.2f}"
                if (folder / "relax.json").exists():
                    kept[branch] = json.loads((folder / "relax.json").read_text())["branch_kept"]
                    if kept[branch]:
                        elements, frames[branch] = rw.read_xyz(folder / "last.xyz")
                elif any(not json.loads(p.read_text())["branch_kept"] for p in closing.glob(f"{branch}_R*/relax.json")):
                    kept[branch] = False                                # the chain of this branch ended at another distance: no such state here
            if len(kept) < 2:
                print(PDB, f"R={target:.2f}: the closing scan is not finished at this distance; skipped", flush=True)
                continue
            if not frames:
                print(PDB, f"R={target:.2f}: no relaxed frame with the proton on its own glutamate; skipped", flush=True)
                continue
            frame_d, frame_a = frames.get("E3922"), frames.get("E3848")
            both = frame_d is not None and frame_a is not None
            n_water = (len(elements) - 34) // 3
            water_oxygens = [34 + 3 * k for k in range(n_water)]
            movable = rw.SITE + list(range(34, len(elements)))
            ends = [local(f, a, d) for f in (frame_d, frame_a) if f is not None]
            n = int(round((target - 2 * OPTIONS["wall"]) / OPTIONS["spacing"])) + 1
            axial = np.linspace(OPTIONS["wall"], target - OPTIONS["wall"], n)
            if both:
                weight = np.clip((axial - ends[0][0]) / (ends[1][0] - ends[0][0]), 0.0, 1.0)
                offset = (1.0 - weight)[:, None] * ends[0][1:] + weight[:, None] * ends[1][1:]
                moved = float(np.linalg.norm(frame_a - frame_d, axis=1)[[i for i in range(len(elements)) if i != 33]].max())
            else:
                offset = np.repeat(ends[0][1:][None], n, axis=0)
                moved = 0.0
            for lam in (lambdas if both else [0.0 if frame_d is not None else 1.0]):
                name = f"R{target:.2f}_L{lam:.2f}"
                path = out / f"{name}.json"
                record = json.loads(path.read_text()) if path.exists() else {}
                xyz = frame(lam, frame_d, frame_a, a, d, target)
                origin, e1, e2, e3 = axes(xyz, a, d)
                site = Site(out / name, manifest, elements, small, lj, movable, water_oxygens)
                rw.write_xyz(out / f"{name}_frame.xyz", elements, xyz, f"{PDB} {name} frame (proton as interpolated)")
                points, arc, before = [], 0.0, None
                for k in range(n):
                    position = origin + axial[k] * e1 + offset[k, 0] * e2 + offset[k, 1] * e3
                    arc += 0.0 if before is None else float(np.linalg.norm(position - before))
                    before = position
                    trial = xyz.copy()
                    trial[33] = position
                    e_lj, _ = site.lennard_jones(trial)
                    e_svp = site.quantum(trial, small, False, "svpE")[0] + e_lj
                    e_tzvp = None
                    if OPTIONS["basis"] == "tzvp" and (k % OPTIONS["every"] == 0 or k == n - 1):
                        e_tzvp = site.quantum(trial, final, False, "tzvp")[0] + e_lj
                    elif record.get("points") and len(record["points"]) == n:
                        e_tzvp = record["points"][k].get("E_tzvp_kcal_mol")
                    to_a, to_d = float(np.linalg.norm(position - xyz[a])), float(np.linalg.norm(position - xyz[d]))
                    points.append(dict(axial_A=float(axial[k]), s_A=arc, H_to_E3848_A=to_a, H_to_E3922_A=to_d, q_A=to_a - to_d, E_svp_kcal_mol=e_svp, E_tzvp_kcal_mol=e_tzvp,
                                       proton=position.tolist()))
                    print(PDB, name, f"point {k + 1:2d}/{n}  H {to_d:.2f} A from E3922, {to_a:.2f} A from E3848  E(SVP)={e_svp:.2f}" + ("" if e_tzvp is None else f"  E(TZVP)={e_tzvp:.2f}"), flush=True)
                record = dict(structure=PDB, R_A=target, frame_lambda=lam, both_frames=both, branch_kept=kept, bridging_oxygens=pair["names"], waters=n_water,
                              largest_atom_shift_between_frames_A=moved, options=OPTIONS, points=points)
                path.write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
                e = np.array([p["E_svp_kcal_mol"] for p in points])
                print(PDB, name, f"SCANNED {n} points: lowest at {points[int(e.argmin())]['H_to_E3922_A']:.2f} A from E3922; range {e.max() - e.min():.1f} kcal/mol; "
                      f"largest shift of an atom between the two frames {moved:.2f} A", flush=True)
    print(PDB, "FINISHED scans", " ".join(f"{r:.2f}" for r in DISTANCES), flush=True)


if __name__ == "__main__":
    main()
