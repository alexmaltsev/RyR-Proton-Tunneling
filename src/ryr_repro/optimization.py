"""Repeat matched, constrained endpoint optimizations with saved-point restart."""

import csv
import hashlib
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.constraints import FixedPlane
from ase.optimize import BFGS

from .electronic import evaluate, resource_owner
from .io import BOHR_A, EH_KCAL, EH_EV, arrays, read, root, save, verify
from .mechanics import Model, atom_id, contrast, load_coordinates, pullback, quantum, restraint


def curvature_quality(rows):
    for row in rows:
        matrix = np.asarray(row["matrix_Eh_A2"])
        symmetric = .5*(matrix+matrix.T)
        row["relative_antisymmetry"] = float(np.linalg.norm(matrix-matrix.T)/max(np.linalg.norm(symmetric),1e-12))
        row["positive"] = bool(min(row["eigenvalues_Eh_A2"])>1e-4)
    a,b = [np.asarray(row["eigenvalues_Eh_A2"]) for row in rows]
    agreement = bool(np.all(abs(a-b)<=np.maximum(.002,.05*np.maximum(abs(a),abs(b)))))
    return {"qualified":bool(agreement and all(row["positive"] and row["relative_antisymmetry"]<=.02 for row in rows)),
            "two_step_agreement":agreement,"rows":rows,"H_subspace_only":True}


def run_phase(atoms, folder, name, fmax, steps, maxstep):
    progress = folder/(name+"_progress.json")
    completed = read(progress)["completed_steps"] if progress.exists() else 0
    with BFGS(atoms,logfile=str(folder/(name+".log")),restart=str(folder/(name+"_BFGS.json")),maxstep=maxstep) as optimizer:
        def checkpoint():
            save(progress,{"completed_steps":completed+optimizer.nsteps,"maximum_steps":steps})
        optimizer.attach(checkpoint,interval=1)
        return bool(optimizer.run(fmax=fmax,steps=max(0,steps-completed)))


class ElectronicModel:
    def __init__(self, model, method, folder, backend, threads, memory):
        self.model,self.method,self.folder = model,method,Path(folder)
        self.backend,self.threads,self.memory = backend,threads,memory

    def point(self,x,precision=False):
        method = dict(self.method)
        if precision:
            method["conv_tol"] = 1e-11
        key = hashlib.sha256(np.asarray(x,dtype="<f8").tobytes()+str(sorted(method.items())).encode()).hexdigest()[:24]
        folder = self.folder/key
        folder.mkdir(parents=True,exist_ok=True)
        q,embedding = quantum(self.model.meta,x)
        xyz,charges = folder/"qm.xyz",folder/"embedding.csv"
        if not xyz.exists():
            xyz.write_text("\n".join([str(len(q)),"Registered finite-pocket geometry"]+
                [f"{symbol} {p[0]:.15f} {p[1]:.15f} {p[2]:.15f}" for symbol,p in zip(self.model.meta["qm_elements"],q)])+"\n",newline="\n")
            with charges.open("w",newline="") as handle:
                writer = csv.writer(handle)
                writer.writerow(("x_A","y_A","z_A","charge_e"))
                writer.writerows([*p,float(charge)] for p,charge in zip(embedding,self.model.meta["embedding_charges_e"]))
        raw = evaluate({"xyz":str(xyz),"embedding":str(charges),"method":method,"gradient_required":True},
                       folder,self.backend,self.threads,self.memory)
        classical,cg = self.model.classical(x)
        with np.load(folder/"gradients.npz") as data:
            g = cg+pullback(self.model.meta,x,data["qm_gradient"],data["mm_gradient"])
        energy = raw["quantum_energy_Eh"]*EH_KCAL+classical
        arrays(folder/"physical.npz",xyz_A=x,gradient_kcal_mol_A=g)
        return energy,g,{"folder":str(folder),"quantum_energy_Eh":raw["quantum_energy_Eh"],
                         "residual_MM_energy_kcal_mol":classical}


def chemical_guard(meta,x,state,seed,reference,mobile):
    h = meta["proton"]
    own = atom_id(meta,3849,"OE1") if state=="donor" else atom_id(meta,3923,"OE2")
    acids = [atom_id(meta,residue,name) for residue in (3849,3923) for name in ("OE1","OE2")]
    distance = np.linalg.norm(x[h]-x[own])
    if distance>=1.35 or distance>min(np.linalg.norm(x[h]-x[i]) for i in acids)+1e-9:
        raise RuntimeError("Declared proton basin was lost")
    others = [i for i in mobile if i!=h]
    if others and np.linalg.norm(x[others]-reference[others],axis=1).max()>.75:
        raise RuntimeError("Local accommodation exceeded the registered 0.75 A region")
    if np.linalg.norm(x[h]-seed[h])>1.:
        raise RuntimeError("Reactive H exceeded 1 A from its own state seed")
    hetero = [i for i,row in enumerate(meta["atoms"]) if row["element"] in ("N","O","S")]
    near = {i for i in hetero if np.linalg.norm(x[i]-x[meta["calcium"]])<3.}
    if near-set(meta["qm_physical_ids"]):
        raise RuntimeError("A calcium first-shell ligand is outside the declared QM region")


class LocalCalculator(Calculator):
    implemented_properties = ["energy","forces"]

    def __init__(self,engine,x,seed,reference,ids,state,coefficient,folder):
        super().__init__()
        self.engine,self.base,self.seed,self.reference = engine,x.copy(),seed.copy(),reference.copy()
        self.ids,self.state,self.k,self.folder = ids,state,coefficient,folder

    def calculate(self,atoms=None,properties=None,system_changes=all_changes):
        super().calculate(atoms,properties,system_changes)
        x = self.base.copy();x[self.ids] = self.atoms.positions
        meta = self.engine.model.meta
        chemical_guard(meta,x,self.state,self.seed,self.reference,self.ids)
        energy,g,record = self.engine.point(x)
        er,gr = restraint(x,self.reference,self.ids,meta["proton"],self.k)
        self.results = {"energy":(energy+er)*EH_EV/EH_KCAL,
                        "forces":-(g+gr)[self.ids]*EH_EV/EH_KCAL}
        arrays(self.folder/"checkpoint.npz",xyz_A=x)
        save(self.folder/"checkpoint.json",{"physical_energy_kcal_mol":energy,"restraint_energy_kcal_mol":er,
                                            "point":record})


def optimize(arguments):
    verify()
    package = root()
    study = read(package/"data/study.json")
    cases = study["cycles"] if arguments.case=="all" else [row for row in study["cycles"] if row["name"]==arguments.case]
    if not cases:
        raise ValueError("Unknown mechanical case")
    results = []
    with resource_owner(arguments.backend,arguments.threads):
        for spec in cases:
            folder = Path(arguments.output).resolve()/spec["name"]
            folder.mkdir(parents=True,exist_ok=True)
            binding = {"case":spec,"backend":arguments.backend}
            registration = folder/"registration.json"
            if registration.exists() and read(registration)!=binding:
                raise ValueError("Optimization checkpoints belong to a different case or backend")
            save(registration,binding)
            model = Model(package,study["models"][spec["model"]])
            engine = ElectronicModel(model,study["points"][next(iter(spec["corners"].values()))["point"]]["method"],
                folder/"points",arguments.backend,arguments.threads,arguments.memory_mb)
            reference0 = load_coordinates(package,spec["reference"])
            with np.load(package/spec["field"]) as data:
                field = data["field"].copy()
            endpoints = {}
            try:
                for key,corner in spec["corners"].items():
                    endpoint_folder = folder/key.replace("|","_")
                    endpoint_folder.mkdir(exist_ok=True)
                    done = endpoint_folder/"result.json"
                    if done.exists():
                        endpoints[key] = read(done)
                        continue
                    x = load_coordinates(package,corner["seed"]["coordinates"])
                    if not corner["seed"]["already_deformed"]:
                        x += corner["alpha_A"]*field
                    seed = x.copy()
                    reference = reference0+corner["alpha_A"]*field
                    checkpoint = endpoint_folder/"checkpoint.npz"
                    if checkpoint.exists():
                        with np.load(checkpoint) as data:
                            x = data["xyz_A"].copy()
                    ids = spec["mobile_ids"]
                    calculator = LocalCalculator(engine,x,seed,reference,ids,corner["state"],spec["k_kcal_mol_A2"],endpoint_folder)
                    atoms = Atoms([model.meta["atoms"][i]["element"] for i in ids],positions=x[ids],calculator=calculator)
                    atoms.set_constraint([FixedPlane(slot,field[index]) for slot,index in enumerate(ids)
                                          if np.linalg.norm(field[index])>1e-12])
                    phases = [("joint_coarse",.005,120,.025),("joint_fine",.001,120,.015)] if len(ids)>1 else [("H_only",.001,60,.04)]
                    for name,fmax,steps,maxstep in phases:
                        phase_done = endpoint_folder/(name+".json")
                        if phase_done.exists():
                            continue
                        qualified = run_phase(atoms,endpoint_folder,name,fmax,steps,maxstep)
                        if not qualified:
                            raise RuntimeError(f"Registered optimizer allowance exhausted: {spec['name']}/{key}/{name}")
                        save(phase_done,{"qualified":qualified,"fmax_eV_A":fmax,"maximum_steps":steps})
                    x[ids] = atoms.positions
                    energy,gradient,point = engine.point(x)
                    tight,tight_gradient,_ = engine.point(x,precision=True)
                    if abs(tight-energy)>EH_KCAL*1e-7 or np.max(abs(tight_gradient-gradient))>.001:
                        raise RuntimeError("Endpoint SCF precision check failed")
                    if np.linalg.norm(atoms.get_forces(),axis=1).max()>.001 or np.linalg.norm(gradient[model.meta["proton"]])*EH_EV/EH_KCAL>.001:
                        raise RuntimeError("Endpoint simultaneous stationarity check failed")
                    er,_ = restraint(x,reference,ids,model.meta["proton"],spec["k_kcal_mol_A2"])
                    curvature = []
                    for step in (.002,.004):
                        matrix = np.empty((3,3))
                        for axis in range(3):
                            displacement = np.zeros_like(x);displacement[model.meta["proton"],axis]=step
                            _,plus,_=engine.point(x+displacement);_,minus,_=engine.point(x-displacement)
                            matrix[:,axis]=(plus[model.meta["proton"]]-minus[model.meta["proton"]])/(2*step*EH_KCAL)
                        eigen = np.linalg.eigvalsh(.5*(matrix+matrix.T))
                        curvature.append({"step_A":step,"matrix_Eh_A2":matrix.tolist(),"eigenvalues_Eh_A2":eigen.tolist()})
                    curvature = curvature_quality(curvature)
                    if not curvature["qualified"]:
                        raise RuntimeError("Endpoint proton-curvature positivity, symmetry or two-step check failed")
                    arrays(endpoint_folder/"endpoint.npz",xyz_A=x,gradient_kcal_mol_A=gradient)
                    endpoints[key] = {"qualified":True,"physical_energy_kcal_mol":energy,
                        "restraint_energy_kcal_mol":er,"energy_kcal_mol":energy+er,"point":point,
                        "projected_fmax_eV_A":float(np.linalg.norm(atoms.get_forces(),axis=1).max()),
                        "proton_curvature":curvature}
                    save(done,endpoints[key])
                value = contrast({key:row["energy_kcal_mol"] for key,row in endpoints.items()})
                result = {"case":spec["name"],"qualified":True,"C_kcal_mol":value,
                    "reference_C_kcal_mol":spec["expected_C_kcal_mol"],"endpoints":endpoints,
                    "optimizer":"ASE BFGS; matched affine clamps and registered local restraints"}
                save(folder/"results.json",result);results.append(result)
            finally:
                model.close()
    return {"success":True,"cases":[{"case":row["case"],"C_kcal_mol":row["C_kcal_mol"]} for row in results]}
