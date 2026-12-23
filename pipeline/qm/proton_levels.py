"""Vibrational levels of the proton (H and D) in the frozen-frame potentials of run_proton_scan.py, and the crossing analysis per O...O distance.

For every scanned frame: the one-dimensional Schroedinger equation along the scan path (arc length s, mass of H or D, walls at the two ends of
the scan) is solved on a fine grid.  Reported relative to the lowest point of the potential of that frame: the wells and the barrier top between
them (if there are two wells), the lowest three levels, the share of the ground state on the E3848 side, and whether the ground level lies below
the barrier top.

For every O...O distance with at least three frames the potential is interpolated in lambda (polynomial through the scanned frames) and the same
quantities are followed along lambda (heavy atoms moving from the arrangement relaxed for the proton on E3922, lambda = 0, to the one relaxed
for the proton on E3848, lambda = 1):
  classical proton: the lowest barrier on the surface (path position x lambda) between the E3922 well at lambda = 0 and the E3848 well at lambda = 1;
  quantum proton:   the lambda at which the ground state is shared equally between the two glutamates (found by bisection), the energy needed to
                    bring the heavy atoms there, and there the height of the barrier top above the ground level (positive: the proton crosses
                    under a barrier) and the splitting of the lowest two levels.

Larger basis: a frame with def2-TZVP energies on at least four points is corrected with them (spline of TZVP - SVP along the path); a frame without
borrows the correction of the nearest frame of the same distance that has it (the frames of a distance share their path points).

Other functional: with xc=NAME the energies of run_proton_xc.py (closing/scan_NAME) are added in the same way, as E_NAME - E_PBE0 along the path of
the nearest frame of the same distance that has them.

Across the path: where run_proton_ring.py has been run on the lambda = 0 frame of a distance, two corrections of the height of the barrier top above
the ground level are listed: the energy the proton gains by relaxing across the path at the top minus at the wells (the path overstates the barrier
by this much), and the zero-point energy of the two proton motions across the path at the top minus at the wells (neglected in one dimension).

Usage: python proton_levels.py QM_FOLDER PDB_ID [basis=auto|svp|tzvp] [xc=NAME] [out=levels.json]
Writes QM_FOLDER/PDB_ID/closing/<out> and prints a table.
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh_tridiagonal

HBAR2_2AMU = 0.0481983            # hbar^2 / (2 amu) in kcal/mol A^2
MASS = {"H": 1.00783, "D": 2.01410}
CM = 349.755                      # cm-1 per kcal/mol
GRID = 500
root, pdb = Path(sys.argv[1]), sys.argv[2]
basis = next((t.split("=")[1] for t in sys.argv[3:] if t.startswith("basis=")), "auto")
other = next((t.split("=")[1] for t in sys.argv[3:] if t.startswith("xc=")), None)
target_name = next((t.split("=")[1] for t in sys.argv[3:] if t.startswith("out=")), "levels.json")


def corrections(frames, field):
    """E(field) - E(SVP) along the path for every frame of one distance that has at least four points with that energy."""
    out = {}
    for lam, record in frames.items():
        points = record["points"]
        have = [k for k, p in enumerate(points) if p.get(field) is not None]
        if len(have) >= 4:
            s = np.array([p["s_A"] for p in points])
            out[lam] = (CubicSpline(s[have], np.array([points[k][field] - points[k]["E_svp_kcal_mol"] for k in have]))(s), len(have), len(points))
    return out


def potential(lam, record, sources, which):
    """Energies of a frame on its scan points and the level of theory.  sources: {name: corrections of the frames of this distance}."""
    points = record["points"]
    s = np.array([p["s_A"] for p in points])
    v = np.array([p["E_svp_kcal_mol"] for p in points])
    if which == "tzvp" and not sources.get("tzvp"):
        raise ValueError("No TZVP points at this distance")
    label = "svp"
    for name, known in sources.items():
        if not known:
            continue
        source = min(known, key=lambda frame: abs(frame - lam))
        correction, used, total = known[source]
        if len(correction) != len(v):
            raise ValueError("Frames of one distance with different path points")
        v = v + correction
        label += f" + {name} correction" + ("" if used == total else f" from {used} of {total} points") + ("" if source == lam else f" of the lambda {source:.2f} frame")
    return s, v, label


def across(ring, isotope):
    """Corrections of top - E0 from the ring of run_proton_ring.py: path error and zero-point energy across the path, top minus wells."""
    wells = [p for p in ring["places"] if p["kind"] == "well"]
    tops = [p for p in ring["places"] if p["kind"] == "top"]
    if not tops or any(p["gain_on_relaxing_across_kcal_mol"] is None for p in wells + tops):
        return None
    gain = tops[0]["gain_on_relaxing_across_kcal_mol"] - float(np.mean([p["gain_on_relaxing_across_kcal_mol"] for p in wells]))
    zero_point = tops[0][f"{isotope}_zero_point_across_kcal_mol"] - float(np.mean([p[f"{isotope}_zero_point_across_kcal_mol"] for p in wells]))
    return dict(path_overstates_barrier_kcal_mol=gain, zero_point_across_top_minus_wells_kcal_mol=zero_point, net_change_of_top_above_ground_kcal_mol=zero_point - gain)


def levels(s, v, mass, n=3):
    """Lowest levels and ground-state density of a particle of the given mass in v(s) between walls at the ends of s (uniform grid)."""
    h = s[1] - s[0]
    t = HBAR2_2AMU / mass / h ** 2
    energies, vectors = eigh_tridiagonal(v[1:-1] + 2.0 * t, -t * np.ones(len(s) - 3), select="i", select_range=(0, n - 1))
    density = np.zeros(len(s))
    density[1:-1] = vectors[:, 0] ** 2
    return energies, density


def shape(s, v, half):
    """Wells and barrier top of v(s).  half: s at the middle of the O...O line (used when there is one well)."""
    interior = np.arange(1, len(s) - 1)
    minima = [k for k in interior if v[k] < v[k - 1] and v[k] <= v[k + 1]]
    if not minima:
        minima = [int(np.argmin(v))]
    if len(minima) > 2:
        minima = sorted(sorted(minima, key=lambda k: v[k])[:2])
    out = dict(wells=[dict(s_A=float(s[k]), E=float(v[k])) for k in minima])
    if len(minima) == 2:
        top = minima[0] + int(np.argmax(v[minima[0]:minima[1] + 1]))
        out.update(top_s_A=float(s[top]), top_E=float(v[top]), divide=float(s[top]))
    else:
        out.update(top_s_A=None, top_E=None, divide=float(half))
    return out


def analyse(s, v, half):
    form = shape(s, v, half)
    zero = float(v.min())
    out = dict(wells=[dict(s_A=w["s_A"], E_kcal_mol=w["E"] - zero) for w in form["wells"]], double_well=len(form["wells"]) == 2,
               barrier_top_kcal_mol=None if form["top_E"] is None else form["top_E"] - zero, lowest_point_kcal_mol=zero)
    for isotope, mass in MASS.items():
        energies, density = levels(s, v, mass)
        share = float(density[s > form["divide"]].sum())
        out[isotope] = dict(levels_kcal_mol=[float(e - zero) for e in energies], ground_absolute_kcal_mol=float(energies[0]), share_on_E3848=share,
                            splitting_cm1=float((energies[1] - energies[0]) * CM),
                            top_above_ground_kcal_mol=None if form["top_E"] is None else float(form["top_E"] - energies[0]))
    return out


def minimax(surface, start, goal):
    """Lowest possible highest energy on a path over the grid from start to goal (moves to the 8 neighbours)."""
    best = np.full(surface.shape, np.inf)
    best[start] = surface[start]
    heap = [(surface[start], start)]
    while heap:
        level, (i, j) = heapq.heappop(heap)
        if (i, j) == goal:
            return float(level)
        if level > best[i, j]:
            continue
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                k, m = i + di, j + dj
                if (di or dj) and 0 <= k < surface.shape[0] and 0 <= m < surface.shape[1]:
                    new = max(level, surface[k, m])
                    if new < best[k, m]:
                        best[k, m] = new
                        heapq.heappush(heap, (new, (k, m)))
    return float("inf")


def crossing_along_lambda(fine):
    """fine: {lambda: (grid, v, half)} with at least three frames including lambda = 0 and 1."""
    known = sorted(fine)
    grid, half = fine[known[0]][0], fine[known[0]][2]
    stack = np.array([fine[lam][1] for lam in known])

    def at(lam):
        weights = [np.prod([(lam - other) / (mine - other) for other in known if other != mine]) for mine in known]
        return np.tensordot(np.array(weights), stack, axes=1)

    lams = np.linspace(0.0, 1.0, 101)
    surface = np.array([at(lam) for lam in lams])
    rows = [analyse(grid, surface[k], half) for k in range(len(lams))]
    zero = rows[0]["lowest_point_kcal_mol"]
    start = (0, int(np.argmin(np.where(grid < half, surface[0], np.inf))))
    goal = (len(lams) - 1, int(np.argmin(np.where(grid > half, surface[-1], np.inf))))
    crossing = dict(frames_used=known, reference="lowest point of the lambda = 0 frame", classical_reactant_kcal_mol=float(surface[start] - zero),
                    classical_product_kcal_mol=float(surface[goal] - zero), classical_barrier_kcal_mol=minimax(surface, start, goal) - float(surface[start]))
    for isotope in MASS:
        ground = np.array([row[isotope]["ground_absolute_kcal_mol"] for row in rows])
        share = np.array([row[isotope]["share_on_E3848"] for row in rows])
        out = dict(ground_at_lambda0_kcal_mol=float(ground[0] - zero), ground_at_lambda1_kcal_mol=float(ground[-1] - zero),
                   share_on_E3848_at_lambda0=float(share[0]), share_on_E3848_at_lambda1=float(share[-1]), lambda_of_equal_sharing=None)
        first = next((k for k in range(len(lams) - 1) if share[k] < 0.5 <= share[k + 1]), None)
        if share[0] < 0.5 and first is not None:
            low, high = lams[first], lams[first + 1]
            for _ in range(40):
                middle = 0.5 * (low + high)
                if analyse(grid, at(middle), half)[isotope]["share_on_E3848"] < 0.5:
                    low = middle
                else:
                    high = middle
            star = 0.5 * (low + high)
            row = analyse(grid, at(star), half)
            q = row[isotope]
            out.update(lambda_of_equal_sharing=float(star), share_on_E3848_at_equal_sharing=q["share_on_E3848"],
                       energy_to_reach_equal_sharing_kcal_mol=float(max(ground[:first + 1].max(), q["ground_absolute_kcal_mol"]) - ground[0]),
                       double_well_at_equal_sharing=row["double_well"], wells_at_equal_sharing_kcal_mol=[w["E_kcal_mol"] for w in row["wells"]],
                       barrier_top_at_equal_sharing_kcal_mol=row["barrier_top_kcal_mol"], levels_at_equal_sharing_kcal_mol=q["levels_kcal_mol"],
                       top_above_ground_at_equal_sharing_kcal_mol=q["top_above_ground_kcal_mol"], splitting_at_equal_sharing_cm1=q["splitting_cm1"])
        crossing[isotope] = out
    return crossing


ABSOLUTE = ("E_svp_kcal_mol", "E_tzvp_kcal_mol", "lowest_point_kcal_mol", "ground_absolute_kcal_mol")


def as_written(node):
    """The result as it is written: energies relative to the lowest point of each frame."""
    if isinstance(node, dict):
        return {key: as_written(value) for key, value in node.items() if key not in ABSOLUTE}
    if isinstance(node, list):
        return [as_written(value) for value in node]
    return node


def main():
    closing = root / pdb / "closing"
    records, rings, others = {}, {}, {}
    for path in sorted((closing / "scan").glob("R*_L*.json")):
        record = json.loads(path.read_text())
        if path.stem.endswith("_ring"):
            if round(record["frame_lambda"], 2) == 0.0:
                rings[round(record["R_A"], 2)] = record
            continue
        records.setdefault(round(record["R_A"], 2), {})[round(record["frame_lambda"], 2)] = record
    if other:
        for path in sorted((closing / f"scan_{other}").glob("R*_L*.json")):
            record = json.loads(path.read_text())
            others.setdefault(round(record["R_A"], 2), {})[round(record["frame_lambda"], 2)] = record
    branch = {}
    for name in ("E3922", "E3848"):
        for path in closing.glob(f"{name}_R*/relax.json"):
            r = json.loads(path.read_text())
            branch.setdefault(round(r["R_A"], 2), {})[name] = r
    result = dict(structure=pdb, distances=[])
    for distance in sorted(records, reverse=True):
        frames = records[distance]
        entry = dict(R_A=distance, frames={}, relaxed={name: dict(E_svp_kcal_mol=r["E_svp_kcal_mol"], E_tzvp_kcal_mol=r["E_tzvp_kcal_mol"], branch_kept=r["branch_kept"],
                                                                H_to_E3848_A=r["bridge"]["H_to_E3848_A"], H_to_E3922_A=r["bridge"]["H_to_E3922_A"])
                                                    for name, r in branch.get(distance, {}).items()})
        sources = {"tzvp": {} if basis == "svp" else corrections(frames, "E_tzvp_kcal_mol")}
        if other:
            sources[other] = corrections(others.get(distance, {}), "E_xc_kcal_mol")
        fine, labels = {}, {}
        for lam, record in sorted(frames.items()):
            s, v, labels[lam] = potential(lam, record, sources, basis)
            axial = np.array([p["axial_A"] for p in record["points"]])
            grid = np.linspace(s[0], s[-1], GRID)
            half = float(np.interp(distance / 2.0, axial, s))
            fine[lam] = (grid, CubicSpline(s, v)(grid), half)
            entry["frames"][f"{lam:.2f}"] = dict(analyse(grid, fine[lam][1], half), level_of_theory=labels[lam])
        entry["level_of_theory"] = "; ".join(sorted(set(labels.values())))
        if len(fine) >= 3 and 0.0 in fine and 1.0 in fine:
            entry["crossing"] = crossing_along_lambda(fine)
        if distance in rings:
            entry["across_the_path"] = {isotope: across(rings[distance], isotope) for isotope in MASS}
        result["distances"].append(entry)
    (closing / target_name).write_text(json.dumps(as_written(result), indent=1), encoding="utf-8", newline="\n")
    for entry in result["distances"]:
        print(f"\nR = {entry['R_A']:.2f} A  ({entry['level_of_theory']})  relaxed: " + "; ".join(
            f"{name} E(TZVP) {r['E_tzvp_kcal_mol']:.2f} (H {r['H_to_E3922_A']:.2f} from E3922, {r['H_to_E3848_A']:.2f} from E3848, kept {r['branch_kept']})" if r["E_tzvp_kcal_mol"] is not None
            else f"{name} E(SVP) {r['E_svp_kcal_mol']:.2f}" for name, r in entry["relaxed"].items()))
        for lam, f in entry["frames"].items():
            wells = ", ".join(f"{w['E_kcal_mol']:.2f} at s={w['s_A']:.2f}" for w in f["wells"])
            top = "one well" if f["barrier_top_kcal_mol"] is None else f"top {f['barrier_top_kcal_mol']:.2f}"
            print(f"  lambda {lam}: wells {wells}; {top} | " + " | ".join(
                f"{i}: E0 {f[i]['levels_kcal_mol'][0]:.2f}, E1 {f[i]['levels_kcal_mol'][1]:.2f}, on E3848 {f[i]['share_on_E3848']:.2f}"
                + ("" if f[i]["top_above_ground_kcal_mol"] is None else f", top - E0 {f[i]['top_above_ground_kcal_mol']:+.2f}") for i in MASS))
        if "crossing" in entry:
            c = entry["crossing"]
            print(f"  crossing (frames {', '.join(f'{lam:.2f}' for lam in c['frames_used'])}): classical barrier {c['classical_barrier_kcal_mol']:.2f} (product {c['classical_product_kcal_mol'] - c['classical_reactant_kcal_mol']:+.2f})")
            for i in MASS:
                q = c[i]
                if q["lambda_of_equal_sharing"] is None:
                    print(f"    {i}: no equal sharing between lambda 0 and 1; on E3848 at lambda 0: {q['share_on_E3848_at_lambda0']:.2f}, at lambda 1: {q['share_on_E3848_at_lambda1']:.2f}")
                    continue
                top = "one well" if q["top_above_ground_at_equal_sharing_kcal_mol"] is None else f"top - E0 {q['top_above_ground_at_equal_sharing_kcal_mol']:+.2f} kcal/mol (top {q['barrier_top_at_equal_sharing_kcal_mol']:.2f} above the lowest point)"
                print(f"    {i}: equal sharing at lambda {q['lambda_of_equal_sharing']:.3f} (energy to get there {q['energy_to_reach_equal_sharing_kcal_mol']:.2f} kcal/mol): {top}; "
                      f"splitting {q['splitting_at_equal_sharing_cm1']:.3g} cm-1")
        for i, a in (entry.get("across_the_path") or {}).items():
            if a:
                print(f"    {i} across the path (lambda 0 frame): path overstates the barrier by {a['path_overstates_barrier_kcal_mol']:.2f}; zero-point energy across, top minus wells, "
                      f"{a['zero_point_across_top_minus_wells_kcal_mol']:+.2f}; net change of top - E0 {a['net_change_of_top_above_ground_kcal_mol']:+.2f} kcal/mol")


if __name__ == "__main__":
    main()
