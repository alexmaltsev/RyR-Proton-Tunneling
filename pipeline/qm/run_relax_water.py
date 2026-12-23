"""Water check of the relaxation test: the relaxation of run_relax.py with water molecules on the Ca2+ ion.

The deposited models contain no water, so that in run_relax.py the ion has only three or four ligands, binds them too closely and moves far.
Here water molecules are placed at the free coordination positions of the ion at its deposited position (2.40 A from the ion, at least 2.6 A from
every heavy atom and 1.8 A from every hydrogen of the protein, at least 2.7 A from each other; up to MAX_WATERS, the position farthest from the
protein first).  The water molecules join the quantum region and move with the site.

Moving: the side chains of E3848 and E3922 beyond C-beta, Ca2+, the proton, the water molecules.  Fixed: C-beta and its cap, the peptide group of
T4931/E4932, every point charge.  Energy = PBE0/def2-SVP in the point charges + Lennard-Jones energy between the moving atoms and the environment
atoms (ff14SB; TIP3P for the water oxygen) during the optimisation; the relaxed geometry is then computed with PBE0/def2-TZVP.

Usage: python run_relax_water.py BACKEND THREADS PDB_ID LABEL [LABEL ...] [relaxed=1]     (LABEL: a starting position of positions.json;
       LABEL+ continues a run that stopped at the step limit; checkpointed per step; restartable)
       relaxed=1: <PDB_ID>/relax_water/<LABEL>/last.xyz holds the relaxed structure (the one used for the paper); it is evaluated and no
       atom is moved.  A geometry optimisation does not repeat its path exactly, so a relaxation from scratch ends within about 0.03 A
       of that structure and not on it.
Writes <PDB_ID>/relax_water/waters.json (the placed water molecules, shared by all starts) and <PDB_ID>/relax_water/<LABEL>/relax.json.
"""
import os
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixAtoms
from ase.optimize import BFGS

from ryr_repro.electronic import evaluate, resource_owner

EH_KCAL, BOHR_A, KCAL_EV, KJ_KCAL = 627.5094740631, 0.529177210903, 0.0433641153, 1.0 / 4.184
HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
BACKEND, THREADS, PDB = sys.argv[1], int(sys.argv[2]), sys.argv[3]
SITE = [1, 2, 3, 4, 5, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 32, 33]
OXYGENS = {7: "E3848_OE1", 8: "E3848_OE2", 17: "E3922_OE1", 18: "E3922_OE2"}
MAX_WATERS, CA_O, O_H, HOH = 4, 2.40, 0.9572, np.radians(104.52)
WATER_O_LJ = (3.15075, 0.635968 * KJ_KCAL)                           # TIP3P oxygen: sigma A, epsilon kcal/mol
FMAX, MAXSTEP, STEPS = 0.06, 0.08, 180                              # eV/A, A, optimisation steps
RELAXED = "relaxed=1" in sys.argv[4:]                               # evaluate the relaxed structure in last.xyz, move no atom
FORCE_MARGIN = 1e-3                                                 # eV/A: a given relaxed structure may exceed FMAX by this on another backend


def unit(vector):
    return vector / np.linalg.norm(vector)


def read_xyz(path):
    rows = [line.split() for line in Path(path).read_text().splitlines()[2:] if line.split()]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])


def write_xyz(path, elements, xyz, comment):
    Path(path).write_text("\n".join([str(len(elements)), comment] + [f"{e} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}" for e, p in zip(elements, xyz)]) + "\n", newline="\n")


def place_waters(folder_model):
    """Oxygen and two hydrogens of each water molecule at a free coordination position of the deposited ion."""
    env = json.loads((folder_model / "prepared_environment.json").read_text())
    calcium = np.array(next(a for a in env if a["resname"] == "CA")["xyz"])
    heavy = np.array([a["xyz"] for a in env if a["element"] != "H" and a["resname"] != "CA"])
    hydrogen = np.array([a["xyz"] for a in env if a["element"] == "H"])
    golden, n = np.pi * (3 - np.sqrt(5)), 6000
    z = 1 - 2 * (np.arange(n) + 0.5) / n
    directions = np.column_stack([np.sqrt(1 - z * z) * np.cos(golden * np.arange(n)), np.sqrt(1 - z * z) * np.sin(golden * np.arange(n)), z])
    points = calcium + CA_O * directions
    clearance = np.minimum(np.linalg.norm(points[:, None] - heavy[None], axis=2).min(axis=1) - 2.6,
                           np.linalg.norm(points[:, None] - hydrogen[None], axis=2).min(axis=1) - 1.8)
    chosen = []
    while len(chosen) < MAX_WATERS:
        allowed = clearance > 0
        for p in chosen:
            allowed &= np.linalg.norm(points - p, axis=1) >= 2.7
        if not allowed.any():
            break
        chosen.append(points[np.flatnonzero(allowed)[np.argmax(clearance[allowed])]])
    waters = []
    for oxygen in chosen:
        away = unit(oxygen - calcium)
        side = unit(np.cross(away, [0.3, 0.5, 0.8]))
        waters.append([oxygen.tolist(), (oxygen + O_H * (np.cos(HOH / 2) * away + np.sin(HOH / 2) * side)).tolist(),
                       (oxygen + O_H * (np.cos(HOH / 2) * away - np.sin(HOH / 2) * side)).tolist()])
    return waters


class Site(Calculator):
    implemented_properties = ["energy", "forces"]

    def __init__(self, folder, manifest, elements, method, lj, movable, water_oxygens):
        super().__init__()
        self.folder, self.manifest, self.elements, self.method, self.movable = folder, manifest, elements, method, movable
        with open(manifest["embedding"], newline="") as handle:
            self.charges = np.array([[float(r["x_A"]), float(r["y_A"]), float(r["z_A"])] for r in csv.DictReader(handle)])
        mm = np.array(lj["mm"])
        self.mm_sigma, self.mm_epsilon = mm[:, 0] * 10.0, mm[:, 1] * KJ_KCAL                 # A, kcal/mol
        self.qm = {int(k): (v[0] * 10.0, v[1] * KJ_KCAL) for k, v in lj["qm"].items()}
        for i in water_oxygens:
            self.qm[i] = WATER_O_LJ
        self.history = []

    def lennard_jones(self, xyz):
        energy, gradient = 0.0, np.zeros_like(xyz)
        for i in self.movable:
            sigma_i, epsilon_i = self.qm.get(i, (1.0, 0.0))
            if epsilon_i == 0.0:
                continue
            delta = xyz[i] - self.charges
            r = np.linalg.norm(delta, axis=1)
            sigma, epsilon = 0.5 * (sigma_i + self.mm_sigma), np.sqrt(epsilon_i * self.mm_epsilon)
            s6 = (sigma / r) ** 6
            energy += float(np.sum(4.0 * epsilon * (s6 * s6 - s6)))
            gradient[i] = np.sum((4.0 * epsilon * (-12.0 * s6 * s6 + 6.0 * s6) / r ** 2)[:, None] * delta, axis=0)
        return energy, gradient

    def quantum(self, xyz, method, gradient, tag):
        key = hashlib.sha256(np.round(xyz, 8).tobytes() + json.dumps(method, sort_keys=True).encode()).hexdigest()[:16]
        work = self.folder / "points" / f"{tag}_{key}"
        work.mkdir(parents=True, exist_ok=True)
        write_xyz(work / "input.xyz", self.elements, xyz, f"{PDB} relaxation with water")
        result = evaluate({"xyz": str(work / "input.xyz"), "embedding": self.manifest["embedding"], "method": method, "gradient_required": gradient},
                          work / "calc", BACKEND, THREADS, 30000)
        if not gradient:
            return result["quantum_energy_Eh"] * EH_KCAL, None, result["elapsed_s"]
        with np.load(work / "calc" / "gradients.npz", allow_pickle=False) as data:
            return result["quantum_energy_Eh"] * EH_KCAL, data["qm_gradient"] * EH_KCAL / BOHR_A, result["elapsed_s"]

    def calculate(self, atoms=None, properties=None, system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        xyz = atoms.get_positions()
        e_qm, g_qm, seconds = self.quantum(xyz, self.method, True, "svp")
        e_lj, g_lj = self.lennard_jones(xyz)
        self.results = {"energy": (e_qm + e_lj) * KCAL_EV, "forces": -(g_qm + g_lj) * KCAL_EV}
        moving = np.linalg.norm((g_qm + g_lj)[self.movable], axis=1)
        self.history.append(dict(E_svp_kcal_mol=e_qm, E_lj_kcal_mol=e_lj, max_force_kcal_mol_A=float(moving.max()), seconds=seconds))
        print(PDB, self.folder.name, f"step {len(self.history):3d}  E={e_qm + e_lj:.3f} kcal/mol  LJ {e_lj:.2f}  max force {moving.max():.2f} kcal/mol/A  {seconds:.0f}s", flush=True)


def describe(xyz, base, water_oxygens):
    proton = xyz[33]
    distance = sorted((float(np.linalg.norm(proton - xyz[i])), name) for i, name in OXYGENS.items())
    water_h = sorted((float(np.linalg.norm(proton - xyz[i])), f"water{k + 1}") for k, i in enumerate(water_oxygens))
    heavy = [3, 6, 7, 8, 13, 16, 17, 18, 32]
    moved = np.linalg.norm(xyz[heavy] - base[heavy], axis=1)
    ligands = {**{name: float(np.linalg.norm(xyz[32] - xyz[i])) for i, name in OXYGENS.items()}, "T4931_O": float(np.linalg.norm(xyz[32] - xyz[23])),
               **{f"water{k + 1}": float(np.linalg.norm(xyz[32] - xyz[i])) for k, i in enumerate(water_oxygens)}}
    return dict(proton_on=distance[0][1], OH_A=distance[0][0], proton_next_oxygen=distance[1][1], H_to_next_oxygen_A=distance[1][0],
                H_to_nearest_water_O_A=water_h[0][0] if water_h else None,
                OO_pair_A=float(min(np.linalg.norm(xyz[i] - xyz[j]) for i in (7, 8) for j in (17, 18))),
                Ca_ligand_A=ligands, coordination_number=int(sum(1 for d in ligands.values() if d <= 2.7)),
                Ca_moved_A=float(np.linalg.norm(xyz[32] - base[32])), heavy_rms_moved_A=float(np.sqrt(np.mean(moved ** 2))), heavy_max_moved_A=float(moved.max()))


def main():
    folder_model = HERE / PDB
    manifest = json.loads((folder_model / "manifest.json").read_text())
    lj = json.loads((folder_model / "relax_lj.json").read_text())
    final = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"])
    small = dict(final, basis="def2-svp")
    out = folder_model / "relax_water"
    out.mkdir(exist_ok=True)
    if not (out / "waters.json").exists():
        (out / "waters.json").write_text(json.dumps({"structure": PDB, "rule": "free coordination positions of the deposited Ca2+", "waters": place_waters(folder_model)}, indent=1),
                                         encoding="utf-8")
    waters = np.array(json.loads((out / "waters.json").read_text())["waters"]).reshape(-1, 3)
    n_water = len(waters) // 3
    with resource_owner(BACKEND, THREADS):
        for label in [token for token in sys.argv[4:] if "=" not in token]:
            more = label.endswith("+")
            label = label.rstrip("+")
            folder = out / label
            folder.mkdir(parents=True, exist_ok=True)
            previous = json.loads((folder / "relax.json").read_text()) if (folder / "relax.json").exists() else {}
            if previous.get("finished") and (previous.get("converged") or not more):
                print(PDB, label, "already finished", flush=True)
                continue
            elements, dry = read_xyz(folder_model / "positions" / "inputs" / f"{label}.xyz")
            elements = elements + ["O", "H", "H"] * n_water
            base = np.vstack([dry, waters]) if n_water else dry
            water_oxygens = [34 + 3 * k for k in range(n_water)]
            movable = SITE + list(range(34, 34 + 3 * n_water))
            start = base.copy()
            last = folder / "last.xyz"
            if last.exists():
                _, start = read_xyz(last)
            site = Site(folder, manifest, elements, small, lj, movable, water_oxygens)
            atoms = Atoms(symbols=elements, positions=start)
            atoms.set_constraint(FixAtoms(indices=[i for i in range(len(elements)) if i not in movable]))
            atoms.calc = site
            if RELAXED:
                if not last.exists():
                    raise SystemExit(f"relaxed=1 needs the relaxed structure {last}")
                largest = float(np.sqrt((atoms.get_forces() ** 2).sum(axis=1).max()))
                converged = largest <= FMAX + FORCE_MARGIN
                (folder / "bfgs.log").write_text(f"relaxed structure given; largest force {largest:.6f} eV/A; no atom moved\n", encoding="utf-8")
            else:
                optimizer = BFGS(atoms, logfile=str(folder / "bfgs.log"), maxstep=MAXSTEP)

                def checkpoint():
                    write_xyz(last, elements, atoms.get_positions(), f"{PDB} {label} step {len(site.history)}")
                    with open(folder / "trajectory.xyz", "a", encoding="utf-8", newline="\n") as handle:
                        handle.write("\n".join([str(len(elements)), f"step {len(site.history)}"] + [f"{e} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for e, p in zip(elements, atoms.get_positions())]) + "\n")
                optimizer.attach(checkpoint, interval=1)
                converged = bool(optimizer.run(fmax=FMAX, steps=STEPS))
            xyz = atoms.get_positions()
            e_tzvp, _, seconds = site.quantum(xyz, final, False, "tzvp")
            e_lj, _ = site.lennard_jones(xyz)
            record = dict(structure=PDB, start=label, waters=n_water, finished=True, converged=converged, steps=len(site.history) + int(previous.get("steps", 0)),
                          relaxed_energy_kcal_mol=e_tzvp + e_lj, relaxed_quantum_kcal_mol=e_tzvp, relaxed_LJ_kcal_mol=e_lj,
                          start_geometry=describe(base, base, water_oxygens), relaxed_geometry=describe(xyz, base, water_oxygens), history=site.history)
            (folder / "relax.json").write_text(json.dumps(record, indent=1), encoding="utf-8", newline="\n")
            g = record["relaxed_geometry"]
            print(PDB, label, f"RELAXED with {n_water} waters: E={record['relaxed_energy_kcal_mol']:.2f} kcal/mol; converged {converged} in {record['steps']} steps; "
                  f"proton on {g['proton_on']} (O-H {g['OH_A']:.2f} A; next {g['proton_next_oxygen']} {g['H_to_next_oxygen_A']:.2f} A); O...O {g['OO_pair_A']:.2f} A; "
                  f"Ca ligands {', '.join(f'{k[-7:]} {v:.2f}' for k, v in g['Ca_ligand_A'].items())}; coordination {g['coordination_number']}; "
                  f"Ca moved {g['Ca_moved_A']:.2f} A; site heavy atoms moved {g['heavy_rms_moved_A']:.2f} A rms", flush=True)


if __name__ == "__main__":
    main()
