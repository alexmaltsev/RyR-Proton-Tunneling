#!/usr/bin/env python3
"""Quantum cluster for a closed RyR2 activation site WITHOUT an ion (adapted from prepare_native.py).

Usage: python -I prepare_free.py PDB_ID CHAIN A_RESNUM B_RESNUM T_RESNUM
Same recipe as prepare_native.py: deposited heavy atoms untouched, AMBER hydrogens (hydrogen-only minimisation, both glutamates
ionised), link-H caps, point charges for every residue within 12 A.  Differences: there is no Ca2+, so the 12 A sphere is centred
on the midpoint of the two carboxylate carbons; the quantum region has 33 atoms and charge -1; and, because the two glutamates
are too far apart to share a hydrogen bond, the proton is placed on each of the four carboxylate oxygens in turn, 1.0 A from the
oxygen in the plane of the carboxylate with a C-O-H angle of 110 degrees, in the syn and in the anti position (8 inputs).
Writes <here>/free/<PDB_ID>/ (manifest.json, atom_map.json, embedding.csv, inputs/*.xyz).
"""
from __future__ import annotations

from collections import defaultdict
import csv
import gzip
import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
import openmm as mm
from openmm import unit
from openmm.app import ForceField, Modeller, NoCutoff, Topology, element

HERE = Path(os.environ.get("RYR_QM") or Path(__file__).resolve().parent).resolve()
PDB, CHAIN, RA, RB, RT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
OUT = HERE / "free" / PDB
RAW = HERE.parent / "files" / PDB / f"{PDB}.cif.gz"
THREADS = 16
QM_PARENTS = {(CHAIN, n) for n in (RA, RB, RT, RT + 1)}
LABEL = {RA: "E3848", RB: "E3922"}


def load_raw():
    with gzip.open(RAW, "rt") as handle:
        data = MMCIF2Dict(handle)
    fields = ["id", "auth_asym_id", "auth_seq_id", "auth_comp_id", "auth_atom_id", "type_symbol", "Cartn_x", "Cartn_y", "Cartn_z", "label_alt_id",
              "pdbx_PDB_model_num"]
    atoms = []
    for values in zip(*(data["_atom_site." + field] for field in fields)):
        row = dict(zip(fields, values))
        if row["pdbx_PDB_model_num"] != "1" or row["label_alt_id"] not in (".", "?", "A"):
            continue
        if not row["auth_seq_id"].lstrip("-").isdigit() or row["type_symbol"].upper() in ("H", "D"):
            continue
        atoms.append(dict(source_id=row["id"], chain=row["auth_asym_id"], resnum=int(row["auth_seq_id"]), resname=row["auth_comp_id"],
                          name=row["auth_atom_id"].strip('"'), element=row["type_symbol"].title(),
                          xyz=[float(row[k]) for k in ("Cartn_x", "Cartn_y", "Cartn_z")]))
    return atoms


def key(atom):
    return atom["chain"], atom["resnum"], atom["name"]


def unit_vector(vec):
    return vec / np.linalg.norm(vec)


def write_xyz(path, atoms, comment):
    lines = [str(len(atoms)), comment] + [f"{a['element']} {a['xyz'][0]:.10f} {a['xyz'][1]:.10f} {a['xyz'][2]:.10f}" for a in atoms]
    Path(path).write_text("\n".join(lines) + "\n", newline="\n")


def prepare():
    (OUT / "inputs").mkdir(parents=True, exist_ok=True)
    os.environ["OPENMM_CPU_THREADS"] = str(THREADS)
    random.seed(20260919)
    raw = load_raw()
    lookup = {key(a): a for a in raw}
    centre = (np.array(lookup[CHAIN, RA, "CD"]["xyz"]) + np.array(lookup[CHAIN, RB, "CD"]["xyz"])) / 2
    oxygens = [np.array(lookup[CHAIN, r, n]["xyz"]) for r in (RA, RB) for n in ("OE1", "OE2")]
    ions = [x for x in raw if x["resname"] in ("CA", "MG", "ZN", "NA", "K") and min(np.linalg.norm(np.array(x["xyz"]) - o) for o in oxygens) < 5.0]
    if ions:
        raise RuntimeError(f"An ion is modelled at this site ({ions[0]['resname']}); use prepare_native.py")
    residues = defaultdict(list)
    for atom in raw:
        residues[atom["chain"], atom["resnum"]].append(atom)
    ff = ForceField("amber14-all.xml", "amber14/tip3p.xml")
    selected = {k: rows for k, rows in residues.items() if min(np.linalg.norm(np.array(x["xyz"]) - centre) for x in rows) <= 12.0}
    selected.update({k: residues[k] for k in QM_PARENTS})
    skipped, positions, source_by_key, templates, variants, atom_maps, charge_maps, chains = [], [], {}, {}, [], {}, {}, {}
    topology = Topology()
    for rkey, rows in sorted(selected.items()):
        name = rows[0]["resname"]
        if name not in ff._templates and name != "HIS":
            skipped.append([list(rkey), name])
            continue
        template_name = "HIE" if name == "HIS" else name
        template = ff._templates[template_name]
        expected = {x.name for x in template.atoms if x.element.symbol != "H"}
        actual = {x["name"] for x in rows if x["element"] != "H"}
        if actual != expected:
            raise RuntimeError(f"Incomplete or nonstandard heavy atoms at {rkey}: {actual ^ expected}")
        if rkey[0] not in chains:
            chains[rkey[0]] = topology.addChain(rkey[0])
        residue = topology.addResidue(name, chains[rkey[0]], str(rkey[1]))
        by_name = {}
        for row in rows:
            by_name[row["name"]] = topology.addAtom(row["name"], element.get_by_symbol(row["element"]), residue)
            positions.append(mm.Vec3(*np.array(row["xyz"]) / 10))
            source_by_key[key(row)] = row
        specs = []
        for i, j in template.bonds:
            left, right = template.atoms[i], template.atoms[j]
            if left.element.symbol != "H" and right.element.symbol != "H":
                topology.addBond(by_name[left.name], by_name[right.name])
            elif left.element.symbol == "H":
                specs.append((left.name, right.name))
            else:
                specs.append((right.name, left.name))
        variants.append(specs)
        templates[rkey] = template_name
        charge_maps[rkey] = {x.name: float(x.parameters["charge"]) for x in template.atoms}
        atom_maps[rkey] = by_name
    for (chain, number), by_name in atom_maps.items():
        following = atom_maps.get((chain, number + 1), {})
        if "C" in by_name and "N" in following:
            if np.linalg.norm(np.array(source_by_key[chain, number, "C"]["xyz"]) - np.array(source_by_key[chain, number + 1, "N"]["xyz"])) < 2.0:
                topology.addBond(by_name["C"], following["N"])
    modeller = Modeller(topology, positions * unit.nanometer)
    platform = mm.Platform.getPlatformByName("CPU")
    modeller.addHydrogens(variants=variants, platform=platform)
    residue_templates = {r: templates[r.chain.id, int(r.id)] for r in modeller.topology.residues()}
    system = ff.createSystem(modeller.topology, nonbondedMethod=NoCutoff, constraints=None, rigidWater=False, ignoreExternalBonds=True,
                             residueTemplates=residue_templates)
    for atom in modeller.topology.atoms():
        if atom.element.symbol != "H":
            system.setParticleMass(atom.index, 0)
    integrator = mm.VerletIntegrator(.001)
    context = mm.Context(system, integrator, platform, {"Threads": str(THREADS)})
    context.setPositions(modeller.positions)
    mm.LocalEnergyMinimizer.minimize(context, 1.0, 1000)
    xyz = context.getState(positions=True).getPositions(asNumpy=True).value_in_unit(unit.angstrom)
    del context, integrator
    prepared, error = {}, 0.0
    for atom in modeller.topology.atoms():
        k = atom.residue.chain.id, int(atom.residue.id), atom.name
        row = dict(chain=k[0], resnum=k[1], name=k[2], resname=atom.residue.name, element=atom.element.symbol, xyz=xyz[atom.index].tolist(),
                   charge_e=charge_maps[k[:2]][atom.name], source_id=None)
        if atom.element.symbol != "H":
            source = source_by_key[k]
            error = max(error, float(np.linalg.norm(xyz[atom.index] - source["xyz"])))
            row.update(source_id=source["source_id"], xyz=source["xyz"])
        prepared[k] = row
    if error > 1e-8:
        raise RuntimeError(f"Preparation moved experimental heavy atoms: {error}")

    qm = []

    def add(resnum, name):
        qm.append(dict(prepared[CHAIN, resnum, name]))

    def cap(resnum, parent, removed, name):
        pos, toward = np.array(prepared[CHAIN, resnum, parent]["xyz"]), np.array(prepared[CHAIN, resnum, removed]["xyz"])
        qm.append(dict(chain=CHAIN, resnum=resnum, name=name, resname="CAP", element="H", xyz=(pos + 1.09 * unit_vector(toward - pos)).tolist(), source_id=None))

    for resnum in (RA, RB):
        for name in ("CB", "HB2", "HB3", "CG", "HG2", "HG3", "CD", "OE1", "OE2"):
            add(resnum, name)
        cap(resnum, "CB", "CA", "HCAP")
    for resnum, names in ((RT, ("CA", "HA", "C", "O")), (RT + 1, ("N", "H", "CA", "HA"))):
        for name in names:
            add(resnum, name)
    cap(RT, "CA", "N", "HN_CAP")
    cap(RT, "CA", "CB", "HB_CAP")
    cap(RT + 1, "CA", "C", "HC_CAP")
    cap(RT + 1, "CA", "CB", "HB_CAP")
    proton_index = len(qm)
    qm.append(dict(chain=CHAIN, resnum=RA, name="HTRANS", resname="GLH", element="H", xyz=centre.tolist(), source_id=None))
    if len(qm) != 33:
        raise RuntimeError(f"Unexpected QM atom count {len(qm)}")
    for row in qm:
        row.pop("charge_e", None)
    embedding = [row for k, row in prepared.items() if k[:2] not in QM_PARENTS]
    with (OUT / "embedding.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["chain", "resnum", "resname", "atom_name", "element", "source_id", "x_A", "y_A", "z_A", "charge_e"])
        writer.writeheader()
        for row in embedding:
            writer.writerow(dict(chain=row["chain"], resnum=row["resnum"], resname=row["resname"], atom_name=row["name"], element=row["element"],
                                 source_id=row["source_id"], x_A=row["xyz"][0], y_A=row["xyz"][1], z_A=row["xyz"][2], charge_e=row["charge_e"]))
    charges = np.array([x["xyz"] for x in embedding])
    points = []
    for resnum in (RA, RB):
        carbon = np.array(lookup[CHAIN, resnum, "CD"]["xyz"])
        for name, other in (("OE1", "OE2"), ("OE2", "OE1")):
            oxygen, partner = np.array(lookup[CHAIN, resnum, name]["xyz"]), np.array(lookup[CHAIN, resnum, other]["xyz"])
            along = unit_vector(carbon - oxygen)                                   # from the oxygen to its carbon
            inplane = unit_vector((partner - carbon) - ((partner - carbon) @ along) * along)       # in the carboxylate plane, toward the other oxygen
            for conformer, sign in (("syn", 1.0), ("anti", -1.0)):
                position = oxygen + 1.0 * (np.cos(np.radians(110.0)) * along + sign * np.sin(np.radians(110.0)) * inplane)
                atoms = [dict(x) for x in qm]
                atoms[proton_index]["xyz"] = position.tolist()
                label = f"{LABEL[resnum]}_{name}_{conformer}"
                path = OUT / "inputs" / f"{label}.xyz"
                write_xyz(path, atoms, f"{PDB} closed site without an ion; proton on {label}")
                others = np.array([x["xyz"] for i, x in enumerate(qm) if i != proton_index])
                points.append(dict(label=label, residue=LABEL[resnum], oxygen=name, conformer=conformer, xyz=str(path),
                                   nearest_point_charge_A=float(np.linalg.norm(charges - position, axis=1).min()),
                                   nearest_quantum_atom_A=float(np.sort(np.linalg.norm(others - position, axis=1))[1])))
    pairs = {f"{m}-{n}": float(np.linalg.norm(np.array(lookup[CHAIN, RA, m]["xyz"]) - np.array(lookup[CHAIN, RB, n]["xyz"]))) for m in ("OE1", "OE2") for n in ("OE1", "OE2")}
    (OUT / "atom_map.json").write_text(json.dumps(qm, indent=1), newline="\n")
    manifest = dict(structure=PDB, chain=CHAIN, site_residues=[RA, RB, RT], OO_A=min(pairs.values()), oxygen_pairs_A=pairs, n_qm_atoms=len(qm), qm_charge=-1,
                    multiplicity=1, proton_local=proton_index, points=points, embedding=str(OUT / "embedding.csv"), n_embedding_charges=len(embedding),
                    embedding_net_charge_e=float(sum(x["charge_e"] for x in embedding)), skipped_unparameterized_residues=skipped,
                    method=dict(xc="pbe0", basis="def2-tzvp", density_fit=True, grid_level=3, conv_tol=1e-8, max_cycle=120, level_shift=0.))
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1), newline="\n")
    print(PDB, f"O...O {manifest['OO_A']:.2f} A, {len(qm)} quantum atoms, {len(embedding)} point charges (net {manifest['embedding_net_charge_e']:+.1f} e), skipped {skipped}")
    for p in points:
        print(f"   {p['label']:<18} nearest point charge {p['nearest_point_charge_A']:.2f} A, nearest other quantum atom {p['nearest_quantum_atom_A']:.2f} A")


if __name__ == "__main__":
    prepare()
