"""Flux-normalized open-channel scattering and independent nuclear checks."""

import numpy as np
from scipy.interpolate import PchipInterpolator

HBAR = 1.054571817e-34
KCAL_J = 4184.0 / 6.02214076e23
KB = 0.00198720425864083
MASSES = {"H": 1.67262192369e-27, "D": 3.3435837724e-27}


def transmission(energy, x, potential, mass):
    """Vectorized Redheffer composition of the archived scalar algorithm."""
    energy, x, potential = (np.asarray(value, dtype=float) for value in (energy, x, potential))
    if (energy.ndim != 1 or x.ndim != 1 or len(x) < 2 or x.shape != potential.shape or
            not np.all(np.diff(x) > 0) or mass <= 0 or not np.isfinite(energy).all() or
            not np.isfinite(potential).all()):
        raise ValueError("Invalid scattering energy, coordinate, potential or mass")
    answer = np.zeros_like(energy)
    reflection = np.ones_like(energy)
    opened = energy > max(potential[0], potential[-1])
    if not opened.any():
        return answer, reflection
    total = energy[opened] * KCAL_J

    def wave(value):
        delta = total - value * KCAL_J
        scale = np.maximum(np.maximum(abs(total), abs(value * KCAL_J)), 1e-30)
        delta = np.where(abs(delta) <= 1e-14 * scale, 1e-14 * scale, delta)
        return np.sqrt(2 * mass * delta.astype(complex)) / HBAR

    kl, kr = wave(potential[0]), wave(potential[-1])
    rl = np.zeros_like(kl)
    rr = np.zeros_like(kl)
    tl = np.ones_like(kl)
    tr = np.ones_like(kl)

    def append(brl, btr, btl, brr):
        nonlocal rl, rr, tl, tr
        denominator = 1 - rr * brl
        if np.any(abs(denominator) < 1e-280):
            raise FloatingPointError("Near-singular scattering composition")
        rl, tr, tl, rr = (rl + tr * brl * tl / denominator,
            tr * btr / denominator, btl * tl / denominator,
            brr + btl * rr * btr / denominator)

    previous = kl
    for width, value in zip(np.diff(x), .5 * (potential[:-1] + potential[1:])):
        current = wave(value)
        denominator = previous + current
        ratio = (previous - current) / denominator
        append(ratio, 2 * current / denominator, 2 * previous / denominator, -ratio)
        phase = np.exp(1j * current * width * 1e-10)
        append(0., phase, phase, 0.)
        previous = current
    denominator = previous + kr
    ratio = (previous - kr) / denominator
    append(ratio, 2 * kr / denominator, 2 * previous / denominator, -ratio)
    answer[opened] = kr.real / kl.real * abs(tl)**2
    reflection[opened] = abs(rl)**2
    if not np.isfinite(answer).all() or answer.min() < -1e-10 or answer.max() > 1 + 1e-8:
        raise FloatingPointError("Unphysical flux transmission")
    return np.clip(answer, 0., 1.), reflection


def thermal(points, mass, temperature=310., segments=400, energy_grid=1601,
            energy_max=40., padding_kbt=25., return_spectrum=False):
    points = np.asarray(points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 5 or not np.all(np.diff(points[:,0]) > 0):
        raise ValueError("The source potential needs five ordered, unique coordinates")
    x = np.linspace(points[0,0], points[-1,0], segments + 1)
    v = PchipInterpolator(points[:,0], points[:,1])(x)
    v = v - v[0]
    barrier = float(v.max())
    kbt = KB * temperature
    emax = max(energy_max, max(0., v[-1]) + padding_kbt*kbt, barrier + padding_kbt*kbt)
    energy = np.linspace(1e-6, emax, energy_grid)
    t, reflection = transmission(energy, x, v, mass)
    weights = np.exp(-np.clip(energy / kbt, 0., 745.))
    norm = float(np.trapezoid(weights, energy))
    flux = float(np.trapezoid(t * weights, energy))
    below = energy < barrier
    low = float(np.trapezoid((t * weights)[below], energy[below])) if below.sum() > 1 else 0.
    classical = float(np.trapezoid((energy >= max(barrier, v[-1])) * weights, energy) / norm)
    result = {"thermal_transmission": flux / norm,
        "thermal_log10T": float(np.log10(max(flux/norm, 1e-300))),
        "below_barrier_fraction_of_transmitted_flux": low / flux if flux > 0 else None,
        "classical_transmission": classical, "barrier_kcal_mol": barrier,
        "product_delta_kcal_mol": float(v[-1]),
        "maximum_unitarity_residual": float(np.max(abs(t + reflection - 1))),
        "segments": segments, "energy_grid": energy_grid, "temperature_K": temperature}
    if return_spectrum:
        result["spectrum"] = {"energy_kcal_mol": energy.tolist(), "transmission": t.tolist(),
                              "below_barrier": below.tolist()}
    return result


def finite_difference_thermal(points, mass, temperature=310., nodes=4096, energy_grid=2400):
    """Independent tridiagonal Green-function discretization of the 1D Hamiltonian."""
    points = np.asarray(points, dtype=float)
    x = np.linspace(points[0,0], points[-1,0], nodes)
    v = PchipInterpolator(points[:,0], points[:,1])(x)
    v -= v[0]
    barrier = float(v.max())
    kbt = KB * temperature
    energy = np.linspace(1e-6, max(20., barrier + 30*kbt, max(0.,v[-1])+30*kbt), energy_grid)
    hopping = HBAR**2 / (2*mass*((x[1]-x[0])*1e-10)**2) / KCAL_J

    def lead(value):
        z = energy - 2*hopping - value
        return .5 * (z - 1j*np.sqrt(np.maximum(0., 4*hopping*hopping - z*z)))

    sl, sr = lead(v[0]), lead(v[-1])
    opened = (energy > max(v[0],v[-1])) & (energy < min(v[0],v[-1]) + 4*hopping)
    pivot = energy.astype(complex) - 2*hopping - v[0] - sl
    log_product = np.log(abs(pivot))
    for index, value in enumerate(v[1:], 1):
        pivot = energy - 2*hopping - value - hopping*hopping / pivot
        if index == len(v) - 1:
            pivot -= sr
        log_product += np.log(abs(pivot))
    broadening = (-2*sl.imag) * (-2*sr.imag)
    t = np.zeros_like(energy)
    t[opened] = np.exp(np.log(broadening[opened]) +
        2*((len(v)-1)*np.log(hopping) - log_product[opened]))
    if not np.isfinite(t).all() or t.max() > 1 + 1e-6:
        raise FloatingPointError("Unphysical finite-difference scattering")
    t = np.clip(t,0.,1.)
    weights = np.exp(-energy/kbt)
    flux = float(np.trapezoid(t*weights,energy))
    below = energy < barrier
    low = float(np.trapezoid((t*weights)[below], energy[below])) if below.sum() > 1 else 0.
    average = flux / float(np.trapezoid(weights,energy))
    return {"thermal_transmission": average, "thermal_log10T": float(np.log10(max(average,1e-300))),
        "below_barrier_fraction_of_transmitted_flux": low/flux if flux > 0 else None,
        "nodes": nodes, "energy_grid": energy_grid, "barrier_kcal_mol": barrier,
        "solver": "independent_finite_difference_Green_function"}
