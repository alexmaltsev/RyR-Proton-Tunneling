"""Closing scan: relaxed states of the hydrated site at fixed distance between the two bridging oxygens, with the proton on either glutamate.

The bridging pair is the closest pair of carboxylate oxygens of E3848 and E3922 in the relaxed bridging state of the water check
(<PDB_ID>/relax_water/pair_E3848/last.xyz).  The distance between these two oxygens is held at R while every other moving atom of
run_relax_water.py (side chains beyond C-beta, Ca2+, the proton, the water molecules) is relaxed with the energy function of that script
(PBE0/def2-SVP in the point charges + Lennard-Jones to the environment); the relaxed geometry is then computed with PBE0/def2-TZVP.

Usage: python run_closing.py BACKEND THREADS PDB_ID BRANCH R [R ...] [start=XYZ] [steps=120] [tzvp=1] [relaxed=1]
       BRANCH  E3848 or E3922: the glutamate that carries the proton
       R       O...O distances in A in the order in which they are relaxed.  The first starts from the relaxed bridging state (or start=XYZ),
               every later one from the relaxed geometry of the one before.  If the proton is on the other glutamate in the starting geometry
               of the chain it is placed 1.00 A from the bridging oxygen of BRANCH on the O...O line.
       The chain stops when the proton has crossed to the other glutamate during a relaxation.  Checkpointed per step; restartable.
       relaxed=1: <PDB_ID>/closing/<BRANCH>_R<R>/last.xyz holds the relaxed structure (the one used for the paper); it is evaluated and no
       atom is moved.  A geometry optimisation does not repeat its path exactly, so a relaxation from scratch ends within about 0.03 A
       of that structure and not on it.
Writes <PDB_ID>/closing/<BRANCH>_R<R>/relax.json and last.xyz.
"""
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms, FixBondLengths
from ase.optimize import BFGS

import run_relax_water as rw
from ryr_repro.electronic import resource_owner

PDB, BRANCH = sys.argv[3], sys.argv[4]
DISTANCES = [float(token) for token in sys.argv[5:] if "=" not in token]
OPTIONS = dict(start="", fmax=0.06, maxstep=0.08, steps=120, tzvp=1, relaxed=0)
for token in sys.argv[5:]:
    if "=" in token:
        key, value = token.split("=", 1)
        OPTIONS[key] = type(OPTIONS[key])(value)
GROUP = {7: [3, 4, 5, 6, 7, 8], 8: [3, 4, 5, 6, 7, 8], 17: [13, 14, 15, 16, 17, 18], 18: [13, 14, 15, 16, 17, 18]}   # CG, HG2, HG3, CD, OE1, OE2

class Site(rw.Site):
    """The energy function of run_relax_water.py with the cache of every point kept per backend (a run may move between CPU and GPU)."""

    def quantum(self, xyz, method, gradient, tag):
        return super().quantum(xyz, method, gradient, tag + rw.BACKEND)


def side(xyz, a, d):
    """The glutamate whose bridging oxygen is nearer to the proton (a: oxygen of E3848, d: oxygen of E3922)."""
    return "E3848" if np.linalg.norm(xyz[33] - xyz[a]) < np.linalg.norm(xyz[33] - xyz[d]) else "E3922"


def set_distance(xyz, a, d, target):
    """Move the two carboxylate groups (from C-gamma) rigidly along the O...O line, half each; the proton moves with the oxygen that carries it."""
    xyz = xyz.copy()
    shift = 0.5 * (target - np.linalg.norm(xyz[a] - xyz[d])) * rw.unit(xyz[a] - xyz[d])
    carrier = min(rw.OXYGENS, key=lambda i: np.linalg.norm(xyz[33] - xyz[i]))
    xyz[GROUP[a]] += shift
    xyz[GROUP[d]] -= shift
    xyz[33] += shift if carrier in GROUP[a] else -shift
    return xyz


def bridge(xyz, a, d):
    h = xyz[33]
    to_a, to_d = float(np.linalg.norm(h - xyz[a])), float(np.linalg.norm(h - xyz[d]))
    u, v = xyz[a] - h, xyz[d] - h
    angle = float(np.degrees(np.arccos(np.clip(np.dot(u, v) / np.linalg.norm(u) / np.linalg.norm(v), -1, 1))))
    return dict(OO_A=float(np.linalg.norm(xyz[a] - xyz[d])), H_to_E3848_A=to_a, H_to_E3922_A=to_d, q_A=to_a - to_d, O_H_O_angle_deg=angle)


def main():
    model = rw.HERE / PDB
    manifest = json.loads((model / "manifest.json").read_text())
    lj = json.loads((model / "relax_lj.json").read_text())
    final = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
    small = dict(final, basis="def2-svp")
    out = model / "closing"
    out.mkdir(exist_ok=True)
    elements, product = rw.read_xyz(model / "relax_water" / "pair_E3848" / "last.xyz")
    a, d = min(((i, j) for i in (7, 8) for j in (17, 18)), key=lambda p: np.linalg.norm(product[p[0]] - product[p[1]]))
    (out / "pair.json").write_text(json.dumps(dict(structure=PDB, E3848_oxygen=a, E3922_oxygen=d, names=[rw.OXYGENS[a], rw.OXYGENS[d]],
                                                   distance_in_relaxed_bridging_state_A=float(np.linalg.norm(product[a] - product[d])))), encoding="utf-8")
    n_water = (len(elements) - 34) // 3
    water_oxygens = [34 + 3 * k for k in range(n_water)]
    movable = rw.SITE + list(range(34, len(elements)))
    fixed = [i for i in range(len(elements)) if i not in movable]
    previous = rw.read_xyz(OPTIONS["start"])[1] if OPTIONS["start"] else product
    with resource_owner(rw.BACKEND, rw.THREADS):
        for target in DISTANCES:
            name = f"{BRANCH}_R{target:.2f}"
            folder = out / name
            last, trajectory = folder / "last.xyz", folder / "trajectory.xyz"
            if OPTIONS["relaxed"] and not last.exists():
                print(PDB, name, "no relaxed structure is given for this distance; the chain ends", flush=True)
                break
            folder.mkdir(exist_ok=True)
            if (folder / "relax.json").exists():
                record = json.loads((folder / "relax.json").read_text())
                print(PDB, name, "already finished", flush=True)
                previous = rw.read_xyz(last)[1]
                if not record["branch_kept"]:
                    print(PDB, name, "the proton had crossed here; the chain ends", flush=True)
                    break
                continue
            if last.exists():
                start = rw.read_xyz(last)[1]
            else:
                start = set_distance(previous, a, d, target)
                if side(start, a, d) != BRANCH:
                    own, other = (a, d) if BRANCH == "E3848" else (d, a)
                    start[33] = start[own] + 1.00 * rw.unit(start[other] - start[own])
            site = Site(folder, manifest, elements, small, lj, movable, water_oxygens)
            atoms = Atoms(symbols=elements, positions=start)
            atoms.set_constraint([FixAtoms(indices=fixed), FixBondLengths([(a, d)], bondlengths=[target])])
            atoms.calc = site
            if OPTIONS["relaxed"]:
                largest = float(np.sqrt((atoms.get_forces() ** 2).sum(axis=1).max()))
                converged = largest <= OPTIONS["fmax"] + rw.FORCE_MARGIN
                (folder / "bfgs.log").write_text(f"relaxed structure given; largest force {largest:.6f} eV/A; no atom moved\n", encoding="utf-8")
                xyz = start
            else:
                optimizer = BFGS(atoms, logfile=str(folder / "bfgs.log"), maxstep=OPTIONS["maxstep"])

                def checkpoint():
                    rw.write_xyz(last, elements, atoms.get_positions(), f"{PDB} {name} step {len(site.history)}")
                    with open(trajectory, "a", encoding="utf-8", newline="\n") as handle:
                        handle.write("\n".join([str(len(elements)), f"step {len(site.history)}"] + [f"{e} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for e, p in zip(elements, atoms.get_positions())]) + "\n")
                optimizer.attach(checkpoint, interval=1)
                converged = bool(optimizer.run(fmax=OPTIONS["fmax"], steps=OPTIONS["steps"]))
                xyz = atoms.get_positions()
                rw.write_xyz(last, elements, xyz, f"{PDB} {name} relaxed")
            e_svp, g_svp, _ = site.quantum(xyz, small, True, "svp")
            e_lj, g_lj = site.lennard_jones(xyz)
            e_tzvp = site.quantum(xyz, final, False, "tzvp")[0] if OPTIONS["tzvp"] else None
            axis = rw.unit(xyz[a] - xyz[d])
            total = g_svp + g_lj
            kept = side(xyz, a, d) == BRANCH
            record = dict(structure=PDB, branch=BRANCH, R_A=target, bridging_oxygens=[rw.OXYGENS[a], rw.OXYGENS[d]], waters=n_water, finished=True, converged=converged,
                          steps=trajectory.read_text().count("step ") if trajectory.exists() else 0, branch_kept=kept,
                          E_svp_kcal_mol=e_svp + e_lj, E_tzvp_kcal_mol=None if e_tzvp is None else e_tzvp + e_lj, E_lj_kcal_mol=e_lj,
                          dE_dR_svp_kcal_mol_A=float(0.5 * np.dot(total[a] - total[d], axis)), bridge=bridge(xyz, a, d),
                          geometry=rw.describe(xyz, product, water_oxygens))
            (folder / "relax.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
            b, g = record["bridge"], record["geometry"]
            print(PDB, name, f"CLOSED at O...O {b['OO_A']:.2f} A: E(SVP)={record['E_svp_kcal_mol']:.2f}" + ("" if e_tzvp is None else f" E(TZVP)={record['E_tzvp_kcal_mol']:.2f}") +
                  f" kcal/mol; dE/dR {record['dE_dR_svp_kcal_mol_A']:+.1f} kcal/mol/A; converged {converged} in {record['steps']} steps; proton {b['H_to_E3848_A']:.2f} A from E3848, "
                  f"{b['H_to_E3922_A']:.2f} A from E3922 (angle {b['O_H_O_angle_deg']:.0f}); on its branch: {kept}; "
                  f"Ca ligands {', '.join(f'{k[-7:]} {v:.2f}' for k, v in g['Ca_ligand_A'].items())}", flush=True)
            previous = xyz
            if not kept:
                print(PDB, name, "the proton crossed to the other glutamate; the chain ends", flush=True)
                break
    print(PDB, BRANCH, "FINISHED chain", " ".join(f"{r:.2f}" for r in DISTANCES), flush=True)


if __name__ == "__main__":
    main()
