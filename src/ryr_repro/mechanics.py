"""Physical QM/MM gradients, link-atom pullback and matched deformation work."""

from pathlib import Path

import numpy as np

from .io import BOHR_A, EH_KCAL, EH_EV, read


def atom_id(meta, residue, name, chain="E"):
    matches = [i for i, row in enumerate(meta["atoms"])
               if (row["chain"], row["resnum"], row["name"]) == (chain,residue,name)]
    if len(matches) != 1:
        raise ValueError(f"Atom identity is not unique: {chain}/{residue}/{name}")
    return matches[0]


def quantum(meta, x):
    q = np.zeros((len(meta["qm_elements"]),3))
    q[meta["qm_slots"]] = x[meta["qm_physical_ids"]]
    for cap in meta["cap_specs"]:
        vector = x[cap["m"]] - x[cap["q"]]
        q[cap["slot"]] = x[cap["q"]] + cap["length_A"] * vector / np.linalg.norm(vector)
    return q, x[meta["embedding_ids"]]


def pullback(meta, x, qm_gradient, embedding_gradient):
    g = np.zeros_like(x)
    np.add.at(g, meta["qm_physical_ids"], qm_gradient[meta["qm_slots"]])
    np.add.at(g, meta["embedding_ids"], embedding_gradient)
    for cap in meta["cap_specs"]:
        vector = x[cap["m"]] - x[cap["q"]]
        radius = np.linalg.norm(vector)
        axis = vector / radius
        jac = cap["length_A"] / radius * (np.eye(3) - np.outer(axis,axis))
        value = qm_gradient[cap["slot"]]
        g[cap["q"]] += (np.eye(3) - jac).T @ value
        g[cap["m"]] += jac.T @ value
    return g * EH_KCAL / BOHR_A


def restraint(x, reference, ids, proton, coefficient):
    weights = np.zeros(len(x))
    weights[ids] = coefficient
    weights[proton] = 0.
    displacement = x - reference
    return .5 * float(np.sum(weights[:,None] * displacement**2)), weights[:,None] * displacement


def project_forces(forces, field, ids):
    result = forces[ids].copy()
    for slot,index in enumerate(ids):
        if np.linalg.norm(field[index]) > 1e-12:
            normal = field[index] / np.linalg.norm(field[index])
            result[slot] -= result[slot] @ normal * normal
    return result


def contrast(values):
    return ((values["0.02|product"] - values["0.0|product"]) -
            (values["0.02|donor"] - values["0.0|donor"]))


class Model:
    def __init__(self, package, record):
        import openmm as mm
        self.meta = read(package / record["meta"])
        self.system = mm.XmlSerializer.deserialize((package / record["residual_MM"]).read_text(encoding="utf-8"))
        self.integrator = mm.VerletIntegrator(.001)
        self.context = mm.Context(self.system,self.integrator,mm.Platform.getPlatformByName("Reference"))

    def classical(self, x):
        from openmm import unit
        self.context.setPositions(x * unit.angstrom)
        state = self.context.getState(getEnergy=True,getForces=True)
        return (float(state.getPotentialEnergy().value_in_unit(unit.kilocalorie_per_mole)),
                -np.asarray(state.getForces(asNumpy=True).value_in_unit(unit.kilocalorie_per_mole/unit.angstrom)).copy())

    def close(self):
        del self.context
        del self.integrator


def load_coordinates(package, relative):
    with np.load(package / relative,allow_pickle=False) as data:
        return data["xyz_A"].copy()


def cycle_results(package, study, spec, models, computed=None):
    model = models[spec["model"]]
    meta = model.meta
    reference = load_coordinates(package,spec["reference"])
    with np.load(package/spec["field"]) as data:
        field = data["field"].copy()
    energy, physical, spring, tight, quality, forces = {},{},{},{},[],{}
    for key,corner in spec["corners"].items():
        point = study["points"][corner["point"]]
        x = load_coordinates(package,point["physical"])
        record = point
        if computed is not None:
            record = read(Path(computed)/"points"/corner["point"]/"result.json")
        mm_energy, mm_gradient = model.classical(x)
        if abs(mm_energy-point["residual_MM_energy_kcal_mol"]) > 1e-6:
            raise ValueError(f"Classical energy replay disagrees: {spec['name']}/{key}")
        physical[key] = record["quantum_energy_Eh"] * EH_KCAL + mm_energy
        er,gr = restraint(x,reference + corner["alpha_A"]*field,spec["mobile_ids"],
                          meta["proton"],spec["k_kcal_mol_A2"])
        spring[key] = er
        energy[key] = physical[key] + er
        if computed is None:
            gradients = np.load(package/point["gradients"],allow_pickle=False)
        else:
            gradients = np.load(Path(computed)/"points"/corner["point"]/"gradients.npz",allow_pickle=False)
        with gradients as data:
            gradient = mm_gradient + pullback(meta,x,data["qm_gradient"],data["mm_gradient"])
        forces[key] = -gradient
        ids = [meta["proton"]] if spec["name"] == "H_only_reference" else spec["mobile_ids"]
        fmax = float(np.linalg.norm(project_forces(-(gradient+gr)*EH_EV/EH_KCAL,field,ids),axis=1).max())
        curvature = corner.get("H_curvature")
        eigen = None if not curvature else min(float(np.linalg.eigvalsh(
            .5*(np.array(row["matrix_Eh_A2"])+np.array(row["matrix_Eh_A2"]).T)).min()) for row in curvature["rows"])
        tighter = study["points"][corner["tighter"]]
        if computed is not None:
            tighter = read(Path(computed)/"points"/corner["tighter"]/"result.json")
        tight[key] = (tighter["quantum_energy_Eh"] - record["quantum_energy_Eh"]) * EH_KCAL
        quality.append({"case":spec["name"],"corner":key,"physical_energy_kcal_mol":physical[key],
            "restraint_energy_kcal_mol":er,"total_energy_kcal_mol":energy[key],
            "projected_fmax_eV_A":fmax,"archived_projected_fmax_eV_A":corner["archived_projected_fmax_eV_A"],
            "SCF_energy_change_Eh":abs(tight[key])/EH_KCAL,"minimum_H_curvature_Eh_A2":eigen})
    value = contrast(energy)
    return ({"case":spec["name"],"role":spec["role"],"k_kcal_mol_A2":spec["k_kcal_mol_A2"],
        "mobile_atoms":len(spec["mobile_ids"]),"C_kcal_mol":value,
        "physical_C_kcal_mol":contrast(physical),"restraint_C_kcal_mol":contrast(spring),
        "donor_work_kcal_mol":energy["0.02|donor"]-energy["0.0|donor"],
        "product_work_kcal_mol":energy["0.02|product"]-energy["0.0|product"],
        "SCF_contrast_change_kcal_mol":abs(contrast(tight)),
        "numerical_resolving_floor_kcal_mol":spec["numerical_resolving_floor_kcal_mol"],
        "archive_replay_error_kcal_mol":abs(value-spec["expected_C_kcal_mol"]),
        "quantity":"restrained_local_potential_energy_double_difference"},quality,forces)
