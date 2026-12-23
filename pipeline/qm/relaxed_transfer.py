"""Relaxed-site scan of the O...O distance in the measures of the manuscript (barrier, thermal transmission, tunneling fraction, H/D ratio, gain).

Input: the frames of run_proton_scan.py (QM_FOLDER/PDB_ID/closing/scan), i.e. the energy of the proton along its path between the two oxygens with the
heavy atoms relaxed at a fixed O...O distance for the proton on E3922 (lambda = 0), for the proton on E3848 (lambda = 1), and half-way; and the two
relaxed states of run_closing.py (QM_FOLDER/PDB_ID/closing/<branch>_R<distance>/relax.json), from which the energy difference of the two states
and their Ca2+ coordination are taken.  No new quantum-mechanical calculation is made here.

Per distance the profile is taken at the level-matched arrangement of the heavy atoms: the arrangement between lambda = 0 and 1 at which the lowest
level of the proton is shared equally between the two glutamates (found by proton_levels.py's interpolation in lambda), which is the arrangement at
which a proton can pass from one well to the other without a change of energy.  Where the lowest level lies on E3848 already at lambda = 0 (short
distances) the lambda = 0 profile is used and the entry is marked level_on_E3848.  The thermal transmission through the profile from the E3922 well to
the E3848 well is computed with ryr_repro.scattering.thermal exactly as for the deposited-geometry profiles of the manuscript (the coordinate is the
arc length of the proton path, so the mass is the full mass of H or D).

Usage: python relaxed_transfer.py QM_FOLDER PDB_ID PACKAGE_SRC [basis=auto|svp] [xc=NAME] [out=relaxed_transfer.json]
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(sys.argv[3])))
sys.path.insert(0, str(Path(__file__).resolve().parent))
arguments = sys.argv[:]
sys.argv = [arguments[0], arguments[1], arguments[2]] + [a for a in arguments[4:] if not a.startswith("out=")]
import proton_levels as pl  # noqa: E402  (reads QM_FOLDER, PDB_ID, basis= and xc= from sys.argv)
from ryr_repro.scattering import MASSES, thermal  # noqa: E402

OUT = next((a.split("=")[1] for a in arguments[4:] if a.startswith("out=")), "relaxed_transfer.json")
TEMPERATURES = (280.0, 310.0, 340.0)


def measures(grid, v, half):
    """Wells, barrier and tunneling numbers of v(grid) for the transfer from the E3922 well (small s) to the E3848 well (large s)."""
    form = pl.shape(grid, v, half)
    out = dict(double_well=len(form["wells"]) == 2)
    if not out["double_well"]:
        return out
    i, j = (int(np.argmin(abs(grid - w["s_A"]))) for w in form["wells"])
    points = np.column_stack([grid[i:j + 1], v[i:j + 1] - v[i]])
    out.update(well_separation_A=float(grid[j] - grid[i]), drive_kcal_mol=float(v[i] - v[j]))
    for kelvin in TEMPERATURES:
        res = {iso: thermal(points, mass, temperature=kelvin) for iso, mass in MASSES.items()}
        tag = "" if kelvin == 310.0 else f"_{kelvin:.0f}K"
        out.update({f"barrier_kcal_mol": res["H"]["barrier_kcal_mol"], f"T_H{tag}": res["H"]["thermal_transmission"],
                    f"below_percent{tag}": 100.0 * res["H"]["below_barrier_fraction_of_transmitted_flux"],
                    f"HD{tag}": res["H"]["thermal_transmission"] / res["D"]["thermal_transmission"],
                    f"gain{tag}": res["H"]["thermal_transmission"] / res["H"]["classical_transmission"]})
    return out


def main():
    closing = pl.root / pl.pdb / "closing"
    records, others, branch = {}, {}, {}
    for path in sorted((closing / "scan").glob("R*_L*.json")):
        if path.stem.endswith("_ring"):
            continue
        record = json.loads(path.read_text())
        records.setdefault(round(record["R_A"], 2), {})[round(record["frame_lambda"], 2)] = record
    if pl.other:
        for path in sorted((closing / f"scan_{pl.other}").glob("R*_L*.json")):
            record = json.loads(path.read_text())
            others.setdefault(round(record["R_A"], 2), {})[round(record["frame_lambda"], 2)] = record
    for name in ("E3922", "E3848"):
        for path in closing.glob(f"{name}_R*/relax.json"):
            r = json.loads(path.read_text())
            branch.setdefault(round(r["R_A"], 2), {})[name] = r
    result = dict(structure=pl.pdb, basis=pl.basis, other_functional=pl.other, distances=[])
    for distance in sorted(records, reverse=True):
        frames = records[distance]
        sources = {"tzvp": {} if pl.basis == "svp" else pl.corrections(frames, "E_tzvp_kcal_mol")}
        if pl.other:
            sources[pl.other] = pl.corrections(others.get(distance, {}), "E_xc_kcal_mol")
        fine, labels = {}, {}
        for lam, record in sorted(frames.items()):
            s, v, labels[lam] = pl.potential(lam, record, sources, pl.basis)
            axial = np.array([p["axial_A"] for p in record["points"]])
            grid = np.linspace(s[0], s[-1], pl.GRID)
            half = float(np.interp(distance / 2.0, axial, s))
            fine[lam] = (grid, CubicSpline(s, v)(grid), half)
        relaxed = branch.get(distance, {})
        entry = dict(OO=distance, level_of_theory="; ".join(sorted(set(labels.values()))), frames=sorted(fine),
                     tzvp_corrected=bool(sources["tzvp"]), other_corrected=bool(pl.other and sources.get(pl.other)))
        entry["relaxed_states"] = {name: dict(converged=bool(r.get("converged")), proton_on=r["geometry"]["proton_on"],
                                              Ca_ligand_A=r["geometry"]["Ca_ligand_A"]) for name, r in sorted(relaxed.items())}
        both = [relaxed.get(name) for name in ("E3922", "E3848")]
        if all(r and r["branch_kept"] and r["E_tzvp_kcal_mol"] is not None for r in both):
            entry["dE_relaxed_states_kcal_mol"] = both[1]["E_tzvp_kcal_mol"] - both[0]["E_tzvp_kcal_mol"]      # E(H on E3848) - E(H on E3922), each relaxed
        if 0.0 not in fine:
            entry.update(kind="one well on E3848", **measures(*fine[max(fine)]))
            result["distances"].append(entry)
            continue
        grid, _, half = fine[0.0]
        zero_frame = pl.analyse(grid, fine[0.0][1], half)
        entry["lambda0"] = dict(measures(grid, fine[0.0][1], half), H_share_on_E3848=zero_frame["H"]["share_on_E3848"], D_share_on_E3848=zero_frame["D"]["share_on_E3848"],
                                H_top_above_ground=zero_frame["H"]["top_above_ground_kcal_mol"], D_top_above_ground=zero_frame["D"]["top_above_ground_kcal_mol"])
        star = None
        if len(fine) >= 3 and 1.0 in fine:
            crossing = pl.crossing_along_lambda(fine)
            star = crossing["H"]["lambda_of_equal_sharing"]
            entry["dE_classical_states_kcal_mol"] = crossing["classical_product_kcal_mol"] - crossing["classical_reactant_kcal_mol"]
        if star is None:
            entry.update(kind="level_on_E3848", lambda_used=0.0, **{k: v for k, v in entry["lambda0"].items()})
        else:
            known = sorted(fine)
            stack = np.array([fine[lam][1] for lam in known])
            weights = [np.prod([(star - b) / (a - b) for b in known if b != a]) for a in known]
            v_star = np.tensordot(np.array(weights), stack, axes=1)
            row = pl.analyse(grid, v_star, half)
            entry.update(kind="level-matched", lambda_used=float(star), energy_to_reach_kcal_mol=crossing["H"]["energy_to_reach_equal_sharing_kcal_mol"],
                         H_top_above_ground=row["H"]["top_above_ground_kcal_mol"], D_top_above_ground=row["D"]["top_above_ground_kcal_mol"],
                         **measures(grid, v_star, half))
            i = int(np.argmin(abs(grid - row["wells"][0]["s_A"])))
            step = max(1, len(grid) // 60)
            entry["profile"] = dict(s_A=[float(x) for x in grid[::step]], E_kcal_mol=[float(x) for x in (v_star - v_star[i])[::step]])
        result["distances"].append(entry)
    (closing / OUT).write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(f"{pl.pdb}  basis {pl.basis}  other functional {pl.other}  ->  {closing / OUT}")
    print("  R(A)  kind             lambda  to reach  barrier  drive   <P>_H      below %   H/D      gain     top-E0(H)  top-E0(D)  dE relaxed  level of theory")
    for e in result["distances"]:
        if "barrier_kcal_mol" not in e:
            print(f"  {e['OO']:.2f}  {e['kind']:<16s} (one well)                                                                    {e.get('dE_relaxed_states_kcal_mol', float('nan')):+8.2f}   {e['level_of_theory'][:40]}")
            continue
        print(f"  {e['OO']:.2f}  {e['kind']:<16s} {e['lambda_used']:.3f}   {e.get('energy_to_reach_kcal_mol', 0.0):5.2f}    {e['barrier_kcal_mol']:6.2f}  {e['drive_kcal_mol']:+6.2f}  {e['T_H']:.3e}  {e['below_percent']:6.1f}  {e['HD']:8.2f} {e['gain']:9.3g}  "
              f"{e['H_top_above_ground']:+8.2f}  {e['D_top_above_ground']:+8.2f}  {e.get('dE_relaxed_states_kcal_mol', float('nan')):+8.2f}   {e['level_of_theory'][:60]}")
        if e["kind"] == "level-matched":
            print(f"        temperature: <P>_H {e['T_H_280K']:.3e} (280 K), {e['T_H_340K']:.3e} (340 K); H/D {e['HD_280K']:.2f}, {e['HD_340K']:.2f}; lambda = 0 frame: barrier {e['lambda0']['barrier_kcal_mol']:.2f}, drive {e['lambda0']['drive_kcal_mol']:+.2f}")


if __name__ == "__main__":
    main()
