"""Checkpointed CPU/GPU electronic replay with the qualified SCF algorithm."""

from contextlib import contextmanager
import csv
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile
import time
import traceback

import numpy as np

from .io import arrays, digest, read, root, save, verify

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

DEFAULT_GPU_LOCK = str(Path(tempfile.gettempdir())/"qmmm_gpu0.lock") if os.name=="nt" else "/tmp/qmmm_gpu0.lock"


def try_lock(fd):
    """Take an exclusive non-blocking lock; raise BlockingIOError if another owner holds it."""
    if fcntl is not None:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        return
    os.lseek(fd,0,os.SEEK_SET)
    try:
        msvcrt.locking(fd,msvcrt.LK_NBLCK,1)
    except OSError as error:
        raise BlockingIOError(*error.args) from error


def unlock(fd):
    if fcntl is not None:
        fcntl.flock(fd,fcntl.LOCK_UN)
        return
    os.lseek(fd,0,os.SEEK_SET)
    msvcrt.locking(fd,msvcrt.LK_UNLCK,1)


@contextmanager
def resource_owner(backend, threads):
    if threads < 1:
        raise ValueError("Thread count must be positive")
    for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):
        os.environ[key] = str(threads)
    if backend == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        yield
        return
    lock = Path(os.environ.get("RYR_GPU_LOCK",DEFAULT_GPU_LOCK))
    os.environ.setdefault("CONTRACT_ENGINE","cupy")
    inherited = os.environ.get("QMMM_GPU_LOCK_FD")
    if inherited:
        fd = int(inherited)
        actual,expected = os.fstat(fd),lock.stat()
        if (actual.st_dev,actual.st_ino) != (expected.st_dev,expected.st_ino):
            raise RuntimeError("Inherited GPU lock does not match the shared lock")
        try_lock(fd)
        yield
        return
    with lock.open("a+") as stream:
        try:
            try_lock(stream.fileno())
        except BlockingIOError as error:
            raise RuntimeError("Another task owns GPU 0; resume after it releases the shared lock") from error
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        try:
            yield
        finally:
            unlock(stream.fileno())


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    count = int(lines[0])
    rows = [(parts[0],tuple(map(float,parts[1:4]))) for line in lines[2:] if (parts:=line.split())]
    if len(rows) != count:
        raise ValueError("XYZ atom count mismatch")
    return rows


def evaluate(point, folder, backend="cpu", threads=32, memory_mb=30000, gradient=None):
    try:
        from pyscf import gto,lib
    except ImportError as error:
        raise RuntimeError("Electronic calculations need PySCF. Create the environment with "
                           "'setup.ps1 cpu' on Windows or 'bash setup.sh cpu' elsewhere.") from error
    from ._electronic_primitives import build_mean_field,occupation_diagnostics,solve_mean_field,to_numpy
    folder = Path(folder)
    folder.mkdir(parents=True,exist_ok=True)
    xyz_path,embedding_path = Path(point["xyz"]),Path(point["embedding"])
    if not xyz_path.is_absolute():
        xyz_path = root()/xyz_path
    if not embedding_path.is_absolute():
        embedding_path = root()/embedding_path
    method = point["method"]
    gradient = point.get("gradient_required",True) if gradient is None else gradient
    versions = {"pyscf":importlib.metadata.version("pyscf")}
    if backend=="gpu":
        name = "gpu4pyscf-cuda12x" if os.name=="nt" else "gpu4pyscf-cuda13x"
        versions[name] = importlib.metadata.version(name)
    identity = {"xyz_sha256":digest(xyz_path),"embedding_sha256":digest(embedding_path),
                "method":method,"gradient":gradient,"backend":backend,"packages":versions}
    fingerprint = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest()
    done = folder/"result.json"
    if done.exists():
        result = read(done)
        if result.get("fingerprint") != fingerprint:
            raise ValueError(f"Checkpoint belongs to another calculation: {folder}")
        if gradient and digest(folder/"gradients.npz") != result["gradient_sha256"]:
            raise ValueError("Checkpoint gradient arrays changed")
        return result
    lib.num_threads(threads)
    rows = list(csv.DictReader(embedding_path.open()))
    coordinates = np.array([[float(row[key]) for key in ("x_A","y_A","z_A")] for row in rows])
    charges = np.array([float(row["charge_e"]) for row in rows])
    atoms = read_xyz(xyz_path)
    mol = gto.M(atom=atoms,unit="Angstrom",basis=method["basis"],charge=method["charge"],
        spin=method["multiplicity"]-1,verbose=4,output=str(folder/"scf.log"),max_memory=memory_mb)
    if backend=="gpu":
        import cupy as cp
        cp.get_default_memory_pool().set_limit(size=6*1024**3)
    mf = build_mean_field(backend,mol,coordinates,charges,method)
    started = time.monotonic()
    density = None
    try:
        initial = mf.get_init_guess(mol,key="minao")
        energy,density,history = solve_mean_field(mf,mol,initial,canonical_newton=True)
        fractional,gap,occupied = occupation_diagnostics(mf.mo_energy,mf.mo_occ)
        electrons = float(np.einsum("ij,ji",to_numpy(density),to_numpy(mf.get_ovlp(mol))))
        if (not np.isfinite(energy) or not np.isfinite(electrons) or not np.isfinite(to_numpy(density)).all() or
                not mf.converged or fractional or gap is None or not np.isfinite(gap) or gap < -1e-8 or
                abs(electrons-mol.nelectron)>1e-5 or occupied*2!=mol.nelectron):
            raise RuntimeError("SCF/electron/Aufbau gate failed")
        result = {"success":True,"fingerprint":fingerprint,"input":identity,"backend":backend,
            "quantum_energy_Eh":float(energy),"occupied_orbitals":occupied,"electron_count":electrons,
            "aufbau_gap_Eh":gap,"fractional_occupations":fractional,"SCF_history":history,
            "gradient_required":gradient,"threads":threads,"memory_mb":memory_mb}
        if gradient:
            if backend=="gpu":
                from gpu4pyscf.lib import cutensor
                from gpu4pyscf.df.grad import rhf as df_gradient
                cp.get_default_memory_pool().set_limit(size=24*1024**3)
                if cutensor.cutensor is not None:
                    def native_contract(pattern,a,b,alpha=1.,beta=0.,out=None):
                        return cutensor.contraction(pattern,a,b,alpha,beta,out=out)
                    df_gradient.contract = native_contract
            calculator = mf.nuc_grad_method()
            if hasattr(calculator,"grid_response"):
                calculator.grid_response = True
            qg = to_numpy(calculator.kernel()).astype(float)
            mg = to_numpy(calculator.grad_hcore_mm(density)+calculator.grad_nuc_mm()).astype(float)
            closure = float(np.linalg.norm(qg.sum(axis=0)+mg.sum(axis=0)))
            if not np.isfinite(qg).all() or not np.isfinite(mg).all() or closure>1e-5:
                raise RuntimeError(f"Nonfinite gradient or force-closure failure: {closure}")
            arrays(folder/"gradients.npz",qm_gradient=qg,mm_gradient=mg)
            result.update(force_closure_Eh_bohr=closure,gradient_sha256=digest(folder/"gradients.npz"))
        arrays(folder/"density.npz",density=to_numpy(density))
        result["elapsed_s"] = time.monotonic()-started
        save(done,result)
        return result
    except Exception as error:
        save(folder/"failure.json",{"type":type(error).__name__,"reason":str(error),
                                    "traceback":traceback.format_exc(),"input":identity})
        raise
    finally:
        mol.stdout.close()
        if backend=="gpu":
            del mf
            if density is not None:
                del density
            cp.get_default_memory_pool().free_all_blocks()


def recompute(arguments):
    verify()
    study = read(root()/"data/study.json")
    if arguments.point == "mechanics-baseline":
        arguments.point = next(row for row in study["cycles"] if row["name"]=="baseline_k50")["corners"]["0.0|donor"]["point"]
    keys = list(study["points"]) if arguments.all else [arguments.point]
    if arguments.list:
        return {"points":[{"id":key,"model":point["model"],"gradient":point["gradient_required"]}
                          for key,point in study["points"].items()]}
    if any(key not in study["points"] for key in keys):
        raise ValueError("Unknown electronic point")
    output = Path(arguments.output).resolve()
    comparisons = []
    with resource_owner(arguments.backend,arguments.threads):
        for index,key in enumerate(keys):
            save(output/"progress.json",{"phase":"electronic_replay","completed":index,"total":len(keys),"point":key})
            point = study["points"][key]
            result = evaluate(point,output/"points"/key,arguments.backend,arguments.threads,arguments.memory_mb)
            delta = abs(result["quantum_energy_Eh"]-point["quantum_energy_Eh"])
            row = {"point":key,"energy_difference_Eh":delta,"energy_gate_passed":delta<=1e-7}
            if point["gradient_required"]:
                with np.load(root()/point["gradients"]) as old,np.load(output/"points"/key/"gradients.npz") as new:
                    maximum = max(float(np.max(abs(old[name]-new[name]))) for name in ("qm_gradient","mm_gradient"))
                row.update(maximum_gradient_difference_Eh_bohr=maximum,gradient_gate_passed=maximum<=1e-5)
            comparisons.append(row)
            save(output/"comparison.json",{"comparisons":comparisons})
            if not row["energy_gate_passed"] or not row.get("gradient_gate_passed",True):
                raise RuntimeError(f"Fresh electronic result differs from the reference: {key}; inspect saved SCF evidence")
    save(output/"progress.json",{"phase":"complete","completed":len(keys),"total":len(keys)})
    return {"success":True,"completed":len(keys),"output":str(output),"backend":arguments.backend}
