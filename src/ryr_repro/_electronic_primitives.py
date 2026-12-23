"""Unmodified qualified numerical primitives; see provenance/source ledger."""
import math
from typing import Any
import numpy as np

def finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None

def to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "get"):
        value = value.get()
    return np.asarray(value)

def occupation_diagnostics(mo_energy: Any, mo_occ: Any) -> tuple[bool, float | None, int]:
    energies = to_numpy(mo_energy).astype(float)
    occupations = to_numpy(mo_occ).astype(float)
    fractional = bool(
        np.any(~(np.isclose(occupations, 0.0, atol=1e-8) | np.isclose(occupations, 2.0, atol=1e-8)))
    )
    occupied = energies[occupations > 1.0]
    unoccupied = energies[occupations < 1.0]
    gap = None
    if occupied.size and unoccupied.size:
        gap = finite(np.min(unoccupied) - np.max(occupied))
    return fractional, gap, int(np.count_nonzero(occupations > 1.0))

def build_mean_field(backend: str, mol: Any, mm_coords: np.ndarray, mm_charges: np.ndarray, method: dict):
    from pyscf import dft, qmmm

    current = dft.RKS(mol)
    if method["density_fit"]:
        current = current.density_fit()
    current.xc = method["xc"]
    current.grids.level = int(method["grid_level"])
    if backend == "gpu":
        from gpu4pyscf import qmmm as gpu_qmmm

        current = current.to_gpu()
        current = gpu_qmmm.mm_charge(current, mm_coords, mm_charges, unit="Angstrom")
    else:
        current = qmmm.mm_charge(current, mm_coords, mm_charges, unit="Angstrom")
    current.conv_tol = float(method["conv_tol"])
    current.max_cycle = int(method["max_cycle"])
    current.level_shift = float(method["level_shift"])
    current.diis_space = 12
    return current

def solve_mean_field(
    mf: Any,
    mol: Any,
    dm0: np.ndarray | None,
    *,
    canonical_newton: bool,
) -> tuple[float, Any, list[dict]]:
    if not canonical_newton:
        energy = float(mf.kernel(dm0=dm0))
        if not bool(mf.converged):
            raise RuntimeError("direct SCF did not converge")
        return energy, mf.make_rdm1(), []
    if dm0 is None:
        raise ValueError("canonical Newton qualification requires a frozen restart density")

    hcore = mf.get_hcore(mol)
    overlap = mf.get_ovlp(mol)
    veff = mf.get_veff(mol, dm0)
    fock = mf.get_fock(h1e=hcore, s1e=overlap, vhf=veff, dm=dm0)
    next_mo_energy, next_mo_coeff = mf.eig(fock, overlap)
    next_mo_occ = mf.get_occ(next_mo_energy, next_mo_coeff)
    history = []
    final_density = None
    energy = math.nan
    for attempt in range(4):
        solver = mf.newton()
        solver.conv_tol = mf.conv_tol
        solver.max_cycle = mf.max_cycle
        solver.level_shift = mf.level_shift
        energy = float(solver.kernel(mo_coeff=next_mo_coeff, mo_occ=next_mo_occ))
        if not bool(solver.converged):
            raise RuntimeError(f"canonical Newton SCF failed on Aufbau attempt {attempt}")
        mf.mo_coeff = solver.mo_coeff
        mf.mo_occ = solver.mo_occ
        mf.mo_energy = solver.mo_energy
        mf.e_tot = solver.e_tot
        mf.converged = solver.converged
        final_density = mf.make_rdm1()
        energy = float(mf.energy_tot(dm=final_density))
        fractional, gap, occupied = occupation_diagnostics(mf.mo_energy, mf.mo_occ)
        history.append(
            {
                "attempt": attempt,
                "energy_hartree": energy,
                "fractional_occupations": fractional,
                "aufbau_gap_hartree": gap,
                "occupied_orbitals": occupied,
            }
        )
        if not fractional and gap is not None and gap >= -1e-8:
            return energy, final_density, history
        if attempt == 3:
            break
        veff = mf.get_veff(mol, final_density)
        fock = mf.get_fock(
            h1e=hcore,
            s1e=overlap,
            vhf=veff,
            dm=final_density,
        )
        next_mo_energy, next_mo_coeff = mf.eig(fock, overlap)
        next_mo_occ = mf.get_occ(next_mo_energy, next_mo_coeff)
    raise RuntimeError(f"bounded Aufbau rescue failed: {history}")
