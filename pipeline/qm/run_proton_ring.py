"""Potential of the proton across its path between the two bridging oxygens: the perpendicular check of run_proton_scan.py.

At the wells and at the barrier top of a scanned frame (a frame with a single well: at the well only) the proton is displaced on a ring of radius
RADIUS in the plane perpendicular to the path (8 positions).  A quadratic surface fitted to the nine energies (ring and centre) gives at each point
  - the slope across the path (zero on a minimum-energy path) and the energy gained when the proton relaxes across the path,
  - the two vibration frequencies of the proton across the path, for H and D, and their zero-point energy.
The gain at the top minus the gain at the well is how much the straight-ish path overestimates the barrier; the zero-point energy across the path at
the top minus that at the well is the correction of a one-dimensional barrier for the two neglected proton motions.

Usage: python run_proton_ring.py BACKEND THREADS PDB_ID R LAMBDA [R LAMBDA ...] [radius=0.10]
Restartable (every energy is cached, in the folder of the scan).  Writes <PDB_ID>/closing/scan/R<R>_L<lambda>_ring.json.
"""
import json
import sys

import numpy as np

import run_relax_water as rw
from ryr_repro.electronic import resource_owner

PDB = sys.argv[3]
NUMBERS = [float(token) for token in sys.argv[4:] if "=" not in token]
FRAMES = list(zip(NUMBERS[0::2], NUMBERS[1::2]))
OPTIONS = dict(radius=0.10)
for token in sys.argv[4:]:
    if "=" in token:
        key, value = token.split("=", 1)
        OPTIONS[key] = type(OPTIONS[key])(value)
CARBON = 16
MASSES = dict(H=1.00783, D=2.01410)
WAVENUMBER = 108.5913            # cm-1 per sqrt(kcal/mol/A^2/amu)
KCAL_PER_CM = 1.0 / 349.755


class Site(rw.Site):
    """The energy function of run_relax_water.py with the cache of every point kept per backend (a run may move between CPU and GPU)."""

    def quantum(self, xyz, method, gradient, tag):
        return super().quantum(xyz, method, gradient, tag + rw.BACKEND)


def stationary(energy):
    """Indices of the wells (at most two, the deepest) and of the top between them (None for a single well)."""
    inner = [k for k in range(1, len(energy) - 1) if energy[k] <= energy[k - 1] and energy[k] < energy[k + 1]]
    if not inner:
        inner = [int(np.argmin(energy))]
    wells = sorted(sorted(inner, key=lambda k: energy[k])[:2])
    if len(wells) == 2 and wells[1] - wells[0] >= 2:
        return wells, wells[0] + int(np.argmax(energy[wells[0]:wells[1] + 1]))
    return [min(wells, key=lambda k: energy[k])], None


def surface(radius, centre, ring, angles):
    """Least-squares quadratic surface through the centre and the ring; returns slope, curvature matrix, residual."""
    x = np.concatenate([[0.0], radius * np.cos(angles)])
    y = np.concatenate([[0.0], radius * np.sin(angles)])
    design = np.column_stack([np.ones_like(x), x, y, 0.5 * x * x, x * y, 0.5 * y * y])
    values = np.concatenate([[centre], ring])
    c, *_ = np.linalg.lstsq(design, values, rcond=None)
    return c[1:3], np.array([[c[3], c[4]], [c[4], c[5]]]), float(np.abs(design @ c - values).max())


def main():
    model = rw.HERE / PDB
    manifest = json.loads((model / "manifest.json").read_text())
    lj = json.loads((model / "relax_lj.json").read_text())
    small = dict(manifest["method"], charge=manifest["qm_charge"], multiplicity=manifest["multiplicity"], basis="def2-svp")
    out = model / "closing" / "scan"
    angles = np.arange(8) * np.pi / 4.0
    radius = OPTIONS["radius"]
    with resource_owner(rw.BACKEND, rw.THREADS):
        for target, lam in FRAMES:
            name = f"R{target:.2f}_L{lam:.2f}"
            if not (out / f"{name}.json").exists():
                print(PDB, name, "no scan of this frame; skipped", flush=True)
                continue
            scan = json.loads((out / f"{name}.json").read_text())
            elements, xyz = rw.read_xyz(out / f"{name}_frame.xyz")
            n_water = (len(elements) - 34) // 3
            site = Site(out / name, manifest, elements, small, lj, rw.SITE + list(range(34, len(elements))), [34 + 3 * k for k in range(n_water)])
            path = np.array([p["proton"] for p in scan["points"]])
            energy = np.array([p["E_svp_kcal_mol"] for p in scan["points"]])
            wells, top = stationary(energy)
            places = [("well", k) for k in wells] + ([("top", top)] if top is not None else [])
            results = []
            for kind, k in places:
                tangent = rw.unit(path[min(k + 1, len(path) - 1)] - path[max(k - 1, 0)])
                towards = xyz[CARBON] - path[k]
                u = rw.unit(towards - np.dot(towards, tangent) * tangent)
                v = np.cross(tangent, u)
                ring = []
                for angle in angles:
                    trial = xyz.copy()
                    trial[33] = path[k] + radius * (np.cos(angle) * u + np.sin(angle) * v)
                    ring.append(site.quantum(trial, small, False, "svpE")[0] + site.lennard_jones(trial)[0])
                slope, curvature, residual = surface(radius, energy[k], np.array(ring), angles)
                stiffness = np.linalg.eigvalsh(curvature)
                bound = bool(stiffness.min() > 0)
                shift = -np.linalg.solve(curvature, slope) if bound else None
                point = scan["points"][k]
                record = dict(kind=kind, point=k, H_to_E3848_A=point["H_to_E3848_A"], H_to_E3922_A=point["H_to_E3922_A"], E_svp_kcal_mol=float(energy[k]),
                              slope_across_kcal_mol_A=float(np.linalg.norm(slope)), stiffness_across_kcal_mol_A2=[float(s) for s in stiffness], fit_residual_kcal_mol=residual,
                              gain_on_relaxing_across_kcal_mol=float(0.5 * slope @ np.linalg.solve(curvature, slope)) if bound else None,
                              shift_on_relaxing_across_A=float(np.linalg.norm(shift)) if bound else None)
                for isotope, mass in MASSES.items():
                    waves = [float(np.sign(s) * WAVENUMBER * np.sqrt(abs(s) / mass)) for s in stiffness]
                    record[f"{isotope}_wavenumbers_across_cm1"] = waves
                    record[f"{isotope}_zero_point_across_kcal_mol"] = float(0.5 * sum(w for w in waves if w > 0) * KCAL_PER_CM)
                results.append(record)
                print(PDB, name, f"RING at the {kind} (H {point['H_to_E3922_A']:.2f} A from E3922, {point['H_to_E3848_A']:.2f} A from E3848): slope across {record['slope_across_kcal_mol_A']:.1f} kcal/mol/A; "
                      f"gain on relaxing across {record['gain_on_relaxing_across_kcal_mol']}; H across {record['H_wavenumbers_across_cm1'][0]:.0f}, {record['H_wavenumbers_across_cm1'][1]:.0f} cm-1; "
                      f"fit residual {residual:.3f} kcal/mol", flush=True)
            (out / f"{name}_ring.json").write_text(json.dumps(dict(structure=PDB, R_A=target, frame_lambda=lam, radius_A=radius, places=results), indent=1), encoding="utf-8", newline="\n")
    print(PDB, "FINISHED rings", " ".join(f"{r:.2f}/{l:.2f}" for r, l in FRAMES), flush=True)


if __name__ == "__main__":
    main()
