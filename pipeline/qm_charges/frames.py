"""Frames for qm_model.build: from the paper's prepared deposited environment, or from an MD frame (build_ca.py system + DCD coordinates)."""
import json
from collections import OrderedDict
from pathlib import Path

import numpy as np

KIND = {3848: "site48", 3922: "site22", 4931: "t31", 4932: "e32"}


def from_prepared(model_folder):
    """The paper's deposited model: prepared_environment.json (all atoms with hydrogens and force-field charges) of prepare_native.py."""
    env = json.loads((Path(model_folder) / "prepared_environment.json").read_text())
    manifest = json.loads((Path(model_folder) / "manifest.json").read_text())
    chain = manifest["chain"]
    a, b, t = manifest.get("site_residues", (3848, 3922, 4931))          # mouse deposits number these residues one lower (charges test, 2026-11-23)
    kind_of = {a: "site48", b: "site22", t: "t31", t + 1: "e32"}
    residues = OrderedDict()
    for a in env:
        key = (a["chain"], a["resnum"])
        if key not in residues:
            kind = "ion" if a["resname"] == "CA" else (kind_of.get(a["resnum"], "other") if a["chain"] == chain else "other")
            kind = "water" if a["resname"] == "HOH" else kind
            residues[key] = dict(key=f"{a['chain']}{a['resnum']}", chain=a["chain"], resnum=a["resnum"], resname=a["resname"], kind=kind, atoms=OrderedDict())
        residues[key]["atoms"][a["name"]] = (a["element"].title() if a["element"] != "CA" else "Ca", np.array(a["xyz"]), a["charge_e"])
    return dict(residues=list(residues.values()))


class MDSystem:
    """Topology, charges and site indices of a build_ca.py system."""

    def __init__(self, build_folder):
        import openmm as mm
        from openmm.app import PDBxFile
        build = Path(build_folder)
        self.meta = json.loads((build / "meta.json").read_text(encoding="utf-8"))
        topology = PDBxFile(str(build / "model.cif")).topology
        system = mm.XmlSerializer.deserialize((build / "system.xml").read_text(encoding="utf-8"))
        nb = next(f for f in system.getForces() if isinstance(f, mm.NonbondedForce))
        charges = np.array([nb.getParticleParameters(i)[0].value_in_unit(mm.unit.elementary_charge) for i in range(system.getNumParticles())])
        site = {"site48": self.meta["E3848"]["CA"], "site22": self.meta["E3922"]["CA"], "t31": self.meta["T4931"]["CA"]}
        residue_of = {a.index: a.residue for a in topology.atoms()}
        kinds = {residue_of[i].index: k for k, i in site.items()}
        t31 = residue_of[site["t31"]]
        e32 = next(r for r in topology.residues() if r.index == t31.index + 1)
        if e32.name not in ("GLU", "GLH") or e32.id != "4932":
            raise RuntimeError(f"residue after T4931 is {e32.name}{e32.id}")
        kinds[e32.index] = "e32"
        kinds[residue_of[self.meta["site_ion"]["index"]].index] = "ion"
        self.residues = []
        for r in topology.residues():
            kind = kinds.get(r.index, "water" if r.name == "HOH" else "other")
            atoms = [(a.name, a.element.symbol, a.index) for a in r.atoms()]
            self.residues.append(dict(key=str(r.index), chain=r.chain.id, resnum=r.id, resname=r.name, kind=kind, atoms=atoms))
        self.charges = charges
        self.ca = self.meta["site_ion"]["index"]

    def frame(self, xyz_A, box_A):
        """Residues with coordinates (A) unwrapped around the Ca2+ by minimum image, per atom."""
        centre = xyz_A[self.ca]
        rel = xyz_A - centre
        rel = rel - box_A * np.round(rel / box_A)
        out = []
        for r in self.residues:
            atoms = OrderedDict((name, (el, centre + rel[i], float(self.charges[i]))) for name, el, i in r["atoms"])
            out.append(dict(r, atoms=atoms))
        return dict(residues=out)
