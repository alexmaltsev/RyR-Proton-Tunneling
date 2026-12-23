"""Every number of the paper, computed from a results folder (the shipped reference results or a fresh run).

Derived from the module that fed the manuscript; the only changes are the configurable results folder (environment variable RYR_RESULTS,
default: the reference folder of this package) and the removal of the draft's placeholders and of analyses that are not part of the
paper.  A missing result raises an error instead of returning a placeholder.  The 'status' strings that
some functions still return are always 'real'.

Residue names are human RyR2 (E3848, E3922, T4931) = mouse deposits E3847, E3921, T4930 = porcine E3849, E3923, T4932.
Sign convention for the manuscript: dE = E(proton on E3848) - E(proton on E3922); q = r(O_E3848-H) - r(O_E3922-H),
so the proton is on E3848 at negative q and on E3922 at positive q (E3848 is drawn on the left in every figure).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RESULTS = Path(os.environ.get("RYR_RESULTS") or HERE.parent / "reference").resolve()
sys.path.insert(0, str(HERE.parent / "src"))
from ryr_repro.scattering import MASSES, thermal  # noqa: E402

# ---------------------------------------------------------------- real: survey (pdb_survey/site_survey.json)
RULE = 3.5                                           # one rule for the whole paper: structures resolved at 3.5 A or better (as deposited)
CLOSED_FREE = ("7U9X", "7U9T", "7UA5", "7UA3", "7U9Q")   # closed human structures without Ca2+ and without the drug ARM210: ion-free models
FREE_MOUSE = ("26IU",)                               # the mouse EGTA data set (local refinement): Supplementary Methods and Supplementary Table 2
# One model per data set: the mouse study deposited each of its five data sets twice, as a model refined from the complete map and as a local
# refinement of the core.  The local refinement is the better resolved (by 0.25-0.33 A) and is the one used in the survey and in the models.
DUPLICATE = {"26IP": "26IU", "26IR": "26IW", "26IO": "26IT", "26IQ": "26IV", "26IS": "26IX"}      # complete map -> local refinement of the same data
COMBINED = {"7VMM": "7VML", "7VMN": "7VML"}          # two classes of one data set -> their combined model, which is the better resolved
STATES = ("closed", "open")                          # the survey covers channels that the entry title assigns to the closed or the open state
SERIES = ("7UA3", "7UA4")                            # Figure 1B,C: closed without Ca2+ and open with Ca2+ (human RyR2-R2474S)
FLAGGED = ("8UXM", "7U9R")                           # ion-oxygen distances below 1.9 A in the deposited model; both lie outside the resolution rule


def all_rows():
    """Every full-length RyR2 cryo-EM entry that the search of 12 November 2026 returned."""
    return json.loads((RESULTS / "pdb_survey" / "site_survey.json").read_text(encoding="utf-8"))


def passes(row):
    return row["resolution"] is not None and row["resolution"] <= RULE + 1e-9


def survey_rows():
    """The structures used in the paper: closed or open channels (state given in the title of the entry) resolved at 3.5 A or better, and the
    better-resolved model where the same data were deposited more than once (the local refinement of a complete-map model; the combined model
    of two classes)."""
    return [r for r in all_rows() if passes(r) and r["state"] in STATES and r["id"] not in DUPLICATE and r["id"] not in COMBINED]


def survey_stats():
    rows = [r for r in survey_rows() if "OO" in r]
    ion = [r for r in rows if "ion" in r and r["id"] not in FLAGGED]
    free_closed = [r for r in rows if "ion" not in r and r["state"] == "closed"]
    both = [r for r in ion if r["A"][0] <= 3.0 and r["B"][0] <= 3.0]

    def ms(values):
        values = np.array(values, dtype=float)
        return float(values.mean()), float(values.std(ddof=1)), int(len(values)), float(values.min()), float(values.max())

    species = [r["organism"] for r in survey_rows()]
    return {"entries": len(survey_rows()), "retrieved": len(all_rows()), "mouse": species.count("Mus musculus"), "human": species.count("Homo sapiens"),
            "OO_ion_human": ms([r["OO"] for r in ion if r["organism"] == "Homo sapiens"]), "OO_ion_mouse": ms([r["OO"] for r in ion if r["organism"] == "Mus musculus"]),
            "OO_closed_free": ms([r["OO"] for r in free_closed]), "OO_ion": ms([r["OO"] for r in ion]), "OO_both": ms([r["OO"] for r in both]),
            "grip_E3922": ms([r["B"][0] for r in ion]), "grip_E3848": ms([r["A"][0] for r in ion]), "grip_T4931": ms([r["T"] for r in ion]),
            "E3848_released": sum(1 for r in ion if r["A"][0] > 3.0), "E3922_released": sum(1 for r in ion if r["B"][0] > 3.0)}


# ---------------------------------------------------------------- prov: open mouse structure 26IT (profile running)
def profile(pdb):
    """Deposited-geometry profile in manuscript sign convention, or None. Returns q, E (zero at the minimum), completed, total."""
    path = RESULTS / "pdb_survey" / "qm" / pdb / "profile.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    data = np.array(record["profile"])
    q, e = data[:, 0], data[:, 1]                        # file and manuscript: q < 0 is the E3848 side
    return {"q": q, "E": e - e.min(), "completed": record["completed"], "total": record["total"], "R": record["R_A"], "record": record}


def two_state(pdb):
    """dE = E(H on E3848) - E(H on E3922) and the depth of the higher well, from a deposited-geometry profile."""
    p = profile(pdb)
    if p is None:
        return None
    q, e = p["q"], p["E"]
    left, right = np.flatnonzero(q < 0), np.flatnonzero(q > 0)
    out = {"completed": p["completed"], "total": p["total"], "R": p["R"]}
    ends = (float(e[np.argmin(abs(q + (p["R"] - 2.0)))]), float(e[np.argmin(abs(q - (p["R"] - 2.0)))]))   # proton 1.0 A from either oxygen
    out["dE_fixed"] = ends[0] - ends[1]

    def well(indices):
        inner = [i for i in indices if 0 < i < len(q) - 1 and e[i] < e[i - 1] and e[i] < e[i + 1]]
        return min(inner, key=lambda i: e[i]) if inner else None

    i, j = well(left), well(right)
    out["E3848_well"], out["E3922_well"] = i is not None, j is not None
    if i is not None and j is not None:
        top = float(e[i:j + 1].max())
        out.update(dE=float(e[i] - e[j]), barrier_from_E3848=top - float(e[i]), barrier_from_E3922=top - float(e[j]))
    else:
        out["dE"] = out["dE_fixed"]
    return out


def value(key, pdb=None):
    """(number, status) of a quantity of a model; raises an error when its run is missing or unfinished."""
    if key == "dE":
        state = two_state(pdb)
        if state and state["completed"] == state["total"]:
            return state["dE"], "real"
        raise FileNotFoundError(f"unfinished or missing profile of {pdb}")
    if key == "dE_no_Ca":
        path = RESULTS / "pdb_survey" / "qm" / pdb / "ca_free.json"
        if path.exists():
            record = json.loads(path.read_text())
            if "dE_without_Ca_kcal_mol" in record:
                return record["dE_without_Ca_kcal_mol"], "real"
        raise FileNotFoundError(path)
    if key == "dE_fixed":                              # proton 1.0 A from either oxygen, with Ca2+ (pairs with dE_no_Ca)
        state = two_state(pdb)
        if state is None:
            raise FileNotFoundError(f"missing profile of {pdb}")
        return state["dE_fixed"], "real"
    raise KeyError(key)


def approach(pdb="26IW"):
    """(entries, status). The computed scan of the O...O distance in a model (run_approach.py: the E3848 side chain moved rigidly along the
    line between the two oxygens), status 'real'.  For 26IW the deposited geometry is appended with deposited=True.  Three of the 91 points
    of the 26IW scan converged with a gap below 1e-3 hartree between the highest occupied and the lowest unoccupied orbital; their energies
    lie within 0.03 kcal/mol of the curve interpolated through the other points (checked 2026-11-13), so the scan is used as it is.  An unfinished scan raises an error."""
    folder = RESULTS / "pdb_survey" / "qm" / pdb / "approach"
    done = folder / "status.txt"
    if not (done.exists() and done.read_text().startswith("COMPLETE")):
        raise FileNotFoundError(f"unfinished or missing approach scan of {pdb}: {done}")
    data = json.loads((folder / "results.json").read_text())
    out = []
    for key in sorted(data["distances"], key=float, reverse=True):
        rows = sorted(data["distances"][key]["rows"], key=lambda r: r["q_A"])
        q = np.array([r["q_A"] for r in rows])
        e = np.array([r["energy_kcal_mol"] for r in rows])
        e = e - e.min()
        distance = data["distances"][key]["OO_A"]
        reach = distance - 2.0
        entry = {"OO": distance, "q": q, "E": e, "barrier": 0.0,
                 "drive": float(e[np.argmin(abs(q - reach))] - e[np.argmin(abs(q + reach))])}

        def well(indices):
            inner = [i for i in indices if 0 < i < len(q) - 1 and e[i] < e[i - 1] and e[i] < e[i + 1]]
            return min(inner, key=lambda i: e[i]) if inner else None

        i, j = well(np.flatnonzero(q < 0)), well(np.flatnonzero(q > 0))
        if i is not None and j is not None and e[i:j + 1].max() - e[j] > 0.05 and j - i >= 4:
            points = np.column_stack([-q[i:j + 1][::-1], e[i:j + 1][::-1] - e[j]])        # from the E3922 well to the E3848 well
            res = {iso: thermal(points, mass * 0.25, temperature=310.0) for iso, mass in MASSES.items()}
            entry.update(barrier=res["H"]["barrier_kcal_mol"], drive=float(e[j] - e[i]), T_H=res["H"]["thermal_transmission"],
                         below=100 * res["H"]["below_barrier_fraction_of_transmitted_flux"], HD=res["H"]["thermal_transmission"] / res["D"]["thermal_transmission"],
                         enhancement=res["H"]["thermal_transmission"] / res["H"]["classical_transmission"])
        out.append(entry)
    if pdb != "26IW":
        return out, "real"
    deposited, state = profile("26IW"), two_state("26IW")
    if deposited is not None and deposited["completed"] == deposited["total"]:
        out.append({"OO": deposited["R"], "q": deposited["q"], "E": deposited["E"], "drive": abs(state["dE"]), "deposited": True,
                    "barrier": state.get("barrier_from_E3922", 0.0) if state["E3922_well"] and state["E3848_well"] else 0.0})
    return out, "real"


def relaxed(pdb="7U9Z", functional=None):
    """(entries, status). The relaxed-site scan of the O...O distance (run_closing.py and run_proton_scan.py in pdb_survey/qm, converted to the
    measures of the manuscript by relaxed_transfer.py): the hydrated site of a model relaxed at a fixed O...O distance with the
    proton on E3922 and with the proton on E3848, and the energy of the proton along its path at the level-matched arrangement of the heavy atoms
    (the arrangement at which the lowest level of the proton is shared equally between the two glutamates).  Entries in order of decreasing
    distance: OO, kind ('level-matched'; 'level_on_E3848', the lowest level lies on E3848 already in the arrangement relaxed for E3922, whose
    profile is then used; 'one well on E3848'), barrier, drive (E3922 well above E3848 well in that profile), T_H, below (%), HD, enhancement,
    T_280, T_340, dE (energy of the relaxed E3848 state minus the relaxed E3922 state), top_H and top_D (barrier top above the lowest level of
    H and D), tzvp (the profile carries the def2-TZVP correction).  functional='wb97x': the same with the wB97X correction along the path;
    functional='svp': without the def2-TZVP correction."""
    name = "relaxed_transfer.json" if functional is None else f"relaxed_transfer_{functional}.json"
    path = RESULTS / "pdb_survey" / "qm" / pdb / "closing" / name
    if not path.exists():
        raise FileNotFoundError(path)
    out = []
    for e in json.loads(path.read_text())["distances"]:
        entry = {"OO": e["OO"], "kind": e["kind"], "barrier": e.get("barrier_kcal_mol", 0.0), "tzvp": e["tzvp_corrected"], "other": e["other_corrected"],
                 "dE": e.get("dE_relaxed_states_kcal_mol")}
        if "T_H" in e:
            entry.update(drive=e["drive_kcal_mol"], T_H=e["T_H"], below=e["below_percent"], HD=e["HD"], enhancement=e["gain"], T_280=e["T_H_280K"],
                         T_340=e["T_H_340K"], top_H=e["H_top_above_ground"], top_D=e["D_top_above_ground"], reach=e.get("energy_to_reach_kcal_mol", 0.0),
                         lam=e["lambda_used"])
        if "lambda0" in e and "drive_kcal_mol" in e["lambda0"]:       # the arrangement relaxed for the proton on E3922, before level matching
            entry["frame0"] = {"uphill": -e["lambda0"]["drive_kcal_mol"], "barrier": e["lambda0"]["barrier_kcal_mol"], "share_H": e["lambda0"]["H_share_on_E3848"]}
        out.append(entry)
    return out, "real"


def across_path(pdb="7U9Z"):
    """{O...O distance: change of the height of the barrier top above the lowest level of H when the proton may also move across its path}
    (run_proton_ring.py on the arrangement relaxed for E3922; proton_levels.py, levels_auto_b.json)."""
    path = RESULTS / "pdb_survey" / "qm" / pdb / "closing" / "levels_auto_b.json"
    out = {}
    for entry in json.loads(path.read_text())["distances"]:
        ring = (entry.get("across_the_path") or {}).get("H")
        if ring:
            out[round(entry["R_A"], 2)] = ring["net_change_of_top_above_ground_kcal_mol"]
    return out


MODELS = ("7UA4", "7U9Z", "26IW", "26IT")        # Ca2+-bound data sets with an energy profile: two open human, then closed and open mouse
FIXED = ("8UXI",)                                # Ca2+-bound human model without a profile: dE with the proton 1.0 A from either oxygen (run_forces.py)
SURVEY_OPEN = ("8RRS", "7VMO", "7VMP", "26IV")   # the remaining Ca2+-bound data sets of the survey (all open, mouse): dE with the proton 1.0 A from
                                                 # either oxygen (run_forces.py); with these, every Ca2+-bound data set has a model
BOUND = MODELS + FIXED + SURVEY_OPEN             # all 9, in the order of Supplementary Table 2
LABEL = {"8RRS": "mouse, open, with caffeine and a nanobody", "7VMO": "mouse, open (class 1 of a Ca2+ data set)",
         "7VMP": "mouse, open (class 2 of the 7VMO data set)", "26IV": "mouse, open, Ca2+ bound (with Ryanozole; local refinement)",
         **{"26IW": "mouse, closed, Ca2+ bound (with Ryanozole; local refinement)", "26IT": "mouse, open, Ca2+ bound (local refinement)",
         "7UA4": "human RyR2-R2474S, PKA-phosphorylated, open, with calmodulin", "7U9Z": "human RyR2-R2474S, PKA-phosphorylated, open",
         "8UXI": "human RyR2-R420W, PKA-phosphorylated, open"}}


def transfer(q, e, temperature=310.0, spectrum=False):
    """Wells, barrier and tunneling numbers of a profile for the transfer from E3922 (q > 0) to E3848 (q < 0)."""
    def well(indices):
        inner = [i for i in indices if 0 < i < len(q) - 1 and e[i] < e[i - 1] and e[i] < e[i + 1]]
        return min(inner, key=lambda i: e[i]) if inner else None

    i, j = well(np.flatnonzero(q < 0)), well(np.flatnonzero(q > 0))
    out = {"E3848_well": i is not None, "E3922_well": j is not None, "barrier": 0.0, "tunneling": False}
    if i is not None and j is not None:
        out.update(dE=float(e[i] - e[j]), barrier=float(e[i:j + 1].max() - e[j]))
        if out["barrier"] > 0.5 and j - i >= 4 and e[j] > e[i]:
            points = np.column_stack([-q[i:j + 1][::-1], e[i:j + 1][::-1] - e[j]])        # from the E3922 well to the E3848 well
            res = {iso: thermal(points, mass * 0.25, temperature=temperature, return_spectrum=spectrum) for iso, mass in MASSES.items()}
            out.update(tunneling=True, barrier=res["H"]["barrier_kcal_mol"], drive=float(e[j] - e[i]), T_H=res["H"]["thermal_transmission"],
                       below=100 * res["H"]["below_barrier_fraction_of_transmitted_flux"], HD=res["H"]["thermal_transmission"] / res["D"]["thermal_transmission"],
                       enhancement=res["H"]["thermal_transmission"] / res["H"]["classical_transmission"], classical=res["H"]["classical_transmission"])
            if spectrum:
                out["spectrum"] = {iso: res[iso]["spectrum"] for iso in res}
            out["points"] = points
    return out


def model(pdb, spectrum=False):
    """Everything the manuscript reports for one deposited-geometry model, or None while its profile is unfinished."""
    p = profile(pdb)
    if p is None or p["completed"] != p["total"]:
        return None
    manifest = json.loads((RESULTS / "pdb_survey" / "qm" / pdb / "manifest.json").read_text())
    grip = manifest["grip"]
    row = next(r for r in survey_rows() if r["id"] == pdb)
    out = transfer(p["q"], p["E"], spectrum=spectrum)
    state = two_state(pdb)
    # dE of the paper: the proton 1.0 A from either oxygen, the same rule in every Ca2+-bound model; the well-to-well difference of the
    # profile ('drive' of transfer()) stays for the barrier and the tunneling numbers
    out.update(id=pdb, R=p["R"], q=p["q"], E=p["E"], dE=state["dE_fixed"], resolution=row["resolution"], state=row["state"], label=LABEL[pdb],
               pair_E3848=grip[f"Ca_A_{manifest['donor']['name']}_A"], pair_E3922=grip[f"Ca_B_{manifest['acceptor']['name']}_A"],
               E3848=tuple(sorted((grip["Ca_A_OE1_A"], grip["Ca_A_OE2_A"]))), E3922=tuple(sorted((grip["Ca_B_OE1_A"], grip["Ca_B_OE2_A"]))),
               T4931=grip["Ca_T_O_A"])
    if out["tunneling"]:
        for label, kelvin in (("T_280", 280.0), ("T_340", 340.0)):
            out[label] = thermal(out["points"], MASSES["H"] * 0.25, temperature=kelvin)["thermal_transmission"]
    return out


# ---------------------------------------------------------------- real: force change and closure of the site (pdb_survey/qm)
QM = RESULTS / "pdb_survey" / "qm"
FORCE_MODELS = ("7UA4", "7U9Z", "8UXI")                                      # the human Ca2+-bound data sets
FORCE_ALL = FORCE_MODELS + ("26IW", "26IT", "8RRS", "7VMO", "7VMP", "26IV")   # every Ca2+-bound model: Figure 4C, Supplementary Table 4 (run_forces.py)
FORCE_STATE = {"7UA4": "open", "7U9Z": "open", "26IW": "closed", "26IT": "open", "8UXI": "open"}
FORCE_SPECIES = {"7UA4": "human", "7U9Z": "human", "26IW": "mouse", "26IT": "mouse", "8UXI": "human"}
FORCE_STATE.update({pdb: "open" for pdb in SURVEY_OPEN})
FORCE_SPECIES.update({pdb: "mouse" for pdb in SURVEY_OPEN})


def bound_rule():
    """How the preference of the proton follows the position of the E3848 oxygen that faces E3922, in the Ca2+-bound models.
    strong: dE <= -15 kcal/mol; moderate: -15 < dE <= -5; none: dE > -5."""
    found = {pdb: preference(pdb) for pdb in BOUND}
    if any(f is None for f in found.values()):
        return None
    rest = list(found.values())
    groups = {"strong": [f for f in rest if f["dE"] <= -15], "moderate": [f for f in rest if -15 < f["dE"] <= -5], "none": [f for f in rest if f["dE"] > -5]}
    for members in groups.values():
        members.sort(key=lambda f: f["pair_E3848"])
    ordered = (max(f["pair_E3848"] for f in groups["none"]) < min(f["pair_E3848"] for f in groups["moderate"] + groups["strong"])
               and max(f["pair_E3848"] for f in groups["moderate"]) < min(f["pair_E3848"] for f in groups["strong"]))
    return {"found": found, "n": len(rest), "ordered": ordered, **groups}


def _unit(v):
    return v / np.linalg.norm(v)


def force_change(pdb):
    """Force change dF = F(proton on E3848) - F(proton on E3922) at the deposited geometry of a model, or None if not computed.

    dF: magnitude on the two hydrogen-bonded oxygens, on Ca2+ and on the carbonyl oxygen of T4931 (kcal/mol/A).
    toward: direction cosine of dF on Ca2+ toward each of these oxygens.
    pull: net dF on each carboxylate (CD, OE1, OE2) along the line from its carbon to Ca2+; positive = pulled toward the ion.
    dE: E(proton on E3848) - E(proton on E3922) with the proton 1.0 A from either oxygen (kcal/mol)."""
    path = QM / pdb / "forces" / "forces.json"
    if not path.exists():
        return None
    record = json.loads(path.read_text())
    atoms = record["atoms"]
    a, b, t = record["site_residues"]
    xyz = np.array([r["xyz_A"] for r in atoms])
    force = np.array([r["dF_kcal_mol_A"] for r in atoms])
    index = {(r["resnum"], r["name"]): i for i, r in enumerate(atoms)}
    ca = next(i for i, r in enumerate(atoms) if r["element"] == "Ca")
    key = {"E3848 O": index[a, record["donor_oxygen"]], "E3922 O": index[b, record["acceptor_oxygen"]], "Ca": ca, "T4931 O": index[t, "O"]}
    group = {"E3848": [index[a, n] for n in ("CD", "OE1", "OE2")], "E3922": [index[b, n] for n in ("CD", "OE1", "OE2")]}
    return {"id": pdb, "dE": record["dE_kcal_mol"], "R": record["R_A"], "state": FORCE_STATE[pdb], "species": FORCE_SPECIES[pdb],
            "dF": {k: float(np.linalg.norm(force[i])) for k, i in key.items()},
            "toward": {k: float(_unit(force[ca]) @ _unit(xyz[i] - xyz[ca])) for k, i in key.items() if k != "Ca"},
            "grip": {k: float(np.linalg.norm(xyz[i] - xyz[ca])) for k, i in key.items() if k != "Ca"},
            "pull": {k: float(force[i].sum(axis=0) @ _unit(xyz[ca] - xyz[i[0]])) for k, i in group.items()},
            # the carbonyl of T4931 (C, O) measured as the carboxylates: net dF along the line from its carbon to Ca2+; positive = toward the ion
            "carbonyl": float(force[[index[t, "C"], index[t, "O"]]].sum(axis=0) @ _unit(xyz[ca] - xyz[index[t, "C"]]))}


def preference(pdb):
    """dE and the hydrogen-bonded pair of a Ca2+-bound model: from its energy profile when that is finished (kind 'profile'), otherwise from
    the two proton positions of its force calculation, 1.0 A from either oxygen (kind 'fixed'); None when neither exists."""
    m = model(pdb)
    if m is not None:
        organism = next(r["organism"] for r in all_rows() if r["id"] == pdb)
        return {"id": pdb, "dE": m["dE"], "R": m["R"], "pair_E3848": m["pair_E3848"], "pair_E3922": m["pair_E3922"], "kind": "profile",
                "state": m["state"], "species": {"Homo sapiens": "human", "Mus musculus": "mouse"}[organism]}
    f = force_change(pdb)
    if f is None:
        return None
    return {"id": pdb, "dE": f["dE"], "R": f["R"], "pair_E3848": f["grip"]["E3848 O"], "pair_E3922": f["grip"]["E3922 O"], "kind": "fixed",
            "state": f["state"], "species": f["species"]}


RELAXED_MODELS = ("7U9Z",)                      # the hydrated model of the relaxed-site scan, relaxed with the O...O distance free (run_relax_water.py)


def relaxed_models():
    """Where the proton ends when a site is relaxed with water molecules at Ca2+ (run_relax_water.py, relax_water_summary.json), or None.

    Per model: 'waters' at the ion; 'lowest': the glutamate that holds the proton in the lowest relaxed state; 'below': energy of each relaxed state
    with the proton on E3848 minus the state with the proton on the E3922 oxygen that does not face E3848 (kcal/mol; one value per starting side);
    'water_on_oxygen': in the lowest state a water molecule donates a hydrogen bond (H...O <= 2.1 A) to the E3848 oxygen of the pair, the oxygen that
    receives the proton; 'oxygen_on_ion': in the lowest state this oxygen is within 2.75 A of Ca2+."""
    path = QM / "relax_water_summary.json"
    if not path.exists():
        return None
    rows = [r for r in json.loads(path.read_text()) if r["setting"] == "water"]
    out = {}
    for pdb in RELAXED_MODELS:
        mine = [r for r in rows if r["model"] == pdb]
        if not mine or not all(r["converged"] for r in mine) or not any(r["start"] == "E3922_OE2_anti" and r["relative"] == 0 for r in mine):
            return None
        manifest = json.loads((QM / pdb / "manifest.json").read_text())
        assert manifest["acceptor"]["name"] == "OE1", "the reference state has the proton on OE2 of E3922, which must be the oxygen that does not face E3848"
        target = manifest["donor"]["local_index"]
        lowest = min(mine, key=lambda r: r["relative"])
        lines = (QM / pdb / "relax_water" / lowest["start"] / "last.xyz").read_text().splitlines()
        xyz = np.array([[float(v) for v in line.split()[1:4]] for line in lines[2:2 + int(lines[0])]])
        water_h = [i for oxygen in range(34, len(xyz), 3) for i in (oxygen + 1, oxygen + 2)]
        out[pdb] = {"waters": lowest["waters"], "lowest": lowest["proton_on"][:5],
                    "below": sorted(r["relative"] for r in mine if r["proton_on"].startswith("E3848")),
                    "water_on_oxygen": bool(min(np.linalg.norm(xyz[i] - xyz[target]) for i in water_h) <= 2.1),
                    "oxygen_on_ion": bool(np.linalg.norm(xyz[32] - xyz[target]) <= 2.75)}
    return out


# ---------------------------------------------------------------- real: relaxed-site levels, Ca2+ shift and open-state match; point-charge
# boundary test
def relaxed_levels(pdb="7U9Z", distances=(2.7, 2.8)):
    """Top of the barrier above the lowest level of the proton and of the deuteron in the level-matched relaxed profiles
    (closing/relaxed_transfer.json; full mass along the arc length, walls at the ends of the path). kcal/mol."""
    path = QM / pdb / "closing" / "relaxed_transfer.json"
    if not path.exists():
        return None
    table = {round(e["OO"], 2): e for e in json.loads(path.read_text())["distances"]}
    return {r: {"top": float(table[round(r, 2)]["H_top_above_ground"]), "top_D": float(table[round(r, 2)]["D_top_above_ground"])} for r in distances}


# O...O distances at which a site was relaxed with the proton on E3922 and with the proton on E3848 and over which the paper averages
# (Figure 4B,D; Methods): 7U9Z 2.60-3.00 A (at 2.55 A and below a proton placed on E3922 moves to E3848), 7UA4 2.50-3.00 A
RELAXED_DISTANCES = {"7UA4": (2.50, 2.55, 2.60, 2.70, 2.80, 2.90, 3.00), "7U9Z": (2.60, 2.65, 2.70, 2.75, 2.80, 2.90, 3.00)}
# Ca2+-oxygen distances of high-resolution protein structures, mean and SD (A), quoted in Figure 4D and in the text: Harding 2006,
# Acta Cryst. D62:678, Table 1 (monodentate carboxylate; main-chain carbonyl).  Literature values, not computed here.
HARDING = {"E3848": (2.33, 0.07), "E3922": (2.33, 0.07), "T4931": (2.36, 0.10)}


def _relaxed_states(pdb):
    """{(branch, R): record of one relaxed state} of a relaxed site: from the summary of the relaxed scan where it exists
    (closing/relaxed_transfer.json, 7U9Z), otherwise from the record that run_closing.py writes for each state (closing/<branch>_R<R>/relax.json)."""
    folder = QM / pdb / "closing"
    out = {}
    summary = folder / "relaxed_transfer.json"
    if summary.exists():
        for e in json.loads(summary.read_text())["distances"]:
            for branch, state in e.get("relaxed_states", {}).items():
                out[branch, round(e["OO"], 2)] = state
        return out
    for path in sorted(folder.glob("*_R*/relax.json")):
        record = json.loads(path.read_text())
        out[record["branch"], round(record["R_A"], 2)] = dict(record["geometry"], converged=record["converged"])
    return out


def relaxed_shift(pdb="7U9Z", distances=(2.7, 2.8)):
    """Where Ca2+ goes when the proton crosses, in a relaxed site (run_closing.py).

    For each fixed O...O distance: the Ca2+-O distances (A) to the nearest oxygen of E3922 and of E3848 and to the carbonyl oxygen of T4931,
    in the arrangement relaxed with the proton on E3922 ('before') and with the proton on E3848 ('after'). Returns {R: {'before': {...},
    'after': {...}}} or None when a state is missing or not converged."""
    states = _relaxed_states(pdb)
    out = {}
    for r in distances:
        out[r] = {}
        for branch, key in (("E3922", "before"), ("E3848", "after")):
            state = states.get((branch, round(r, 2)))
            if not state or not state["converged"] or not state["proton_on"].startswith(branch):
                return None
            ligand = state["Ca_ligand_A"]
            out[r][key] = {"E3922": min(ligand["E3922_OE1"], ligand["E3922_OE2"]), "E3848": min(ligand["E3848_OE1"], ligand["E3848_OE2"]),
                           "T4931": ligand["T4931_O"]}
    return out


def relaxed_mean(pdb):
    """The three Ca2+-oxygen distances of a relaxed site before and after the transfer, averaged over RELAXED_DISTANCES[pdb] (Figure 4B,D),
    and the range of each over these distances."""
    shift = relaxed_shift(pdb, distances=RELAXED_DISTANCES[pdb])
    if shift is None:
        raise FileNotFoundError(f"relaxed states of {pdb}: missing or not converged")
    out = {"distances": {"min": min(shift), "max": max(shift), "n": len(shift)}}
    for state in ("before", "after"):
        out[state] = {res: float(np.mean([shift[r][state][res] for r in shift])) for res in ("E3848", "E3922", "T4931")}
        out[state + "_range"] = {res: {"min": min(shift[r][state][res] for r in shift), "max": max(shift[r][state][res] for r in shift)}
                                 for res in ("E3848", "E3922", "T4931")}
    out["change"] = {res: out["after"][res] - out["before"][res] for res in ("E3848", "E3922", "T4931")}
    return out


def relaxed_geometry(pdb, branch, r):
    """Atom positions (A) of one relaxed state (closing/<branch>_R<r>/last.xyz of run_closing.py), keyed '<resnum> <name>' from atom_map.json
    for the 34 atoms of the model (the water molecules placed on Ca2+ follow them in the file and are not returned).  Figure 4B."""
    folder = QM / pdb / "closing" / f"{branch}_R{r:.2f}"
    entry = json.loads((folder / "relax.json").read_text())
    assert entry.get("converged") and entry["geometry"]["proton_on"].startswith(branch), folder
    names = json.loads((QM / pdb / "atom_map.json").read_text())
    lines = [line.split() for line in (folder / "last.xyz").read_text().splitlines()[2:] if line.strip()]
    out = {}
    for atom, line in zip(names, lines):
        assert atom["element"].capitalize() == line[0].capitalize(), (atom, line)
        out[f"{atom['resnum']} {atom['name']}"] = np.array([float(v) for v in line[1:4]])
    return out


# ---------------------------------------------------------------- real: closed site without Ca2+ on the O...O line; time to cross
FREE_LINE = QM / "free_line"               # run_free_line.py (line profile of a closed site) and wall_points.py (wall of the E3922 well)


def _wells(q, e):
    def well(indices):
        inner = [i for i in indices if 0 < i < len(q) - 1 and e[i] < e[i - 1] and e[i] < e[i + 1]]
        return min(inner, key=lambda i: e[i]) if inner else None
    return well(np.flatnonzero(q < 0)), well(np.flatnonzero(q > 0))


def closed_line(pdb="7UA3"):
    """Energy of the proton on the line between the two nearest carboxylate oxygens of a closed site without Ca2+ (Figure 3A): O...O
    distance R, q and E (kcal/mol above the lowest position), and the barrier that holds the proton on E3922."""
    record = json.loads((FREE_LINE / pdb / "line_profile.json").read_text())
    if record["completed"] != record["total"]:
        raise FileNotFoundError(f"line profile of {pdb}: {record['completed']} of {record['total']} positions")
    rows = sorted(record["rows"], key=lambda r: r["q_A"])
    q, e = np.array([r["q_A"] for r in rows]), np.array([r["relative_kcal_mol"] for r in rows])
    i, j = _wells(q, e)
    return {"id": pdb, "R": record["R_A"], "q": q, "E": e, "positions": len(rows), "barrier": float(e[i:j + 1].max() - e[j]),
            "E3848_well": float(e[i] - e[j])}


def crossing(pdb, temperature=310.0):
    """Time for the proton to cross from E3922 to E3848 in a profile (Figure 3C), from the computed transmission and the levels of the
    proton in the E3922 well (flux formula of the one-dimensional rate, Miller 1974):

        k = (kT/h) <P> / Q,   Q = sum_n exp(-e_n / kT),   time = 1 / k.

    <P>: the thermal transmission of ryr_repro.scattering.thermal (energies from the bottom of the E3922 well, coordinate q, mass m/4, as in
    transfer()).  e_n: levels of the proton in the E3922 well on the same coordinate, with the same mass and zero of energy, between the top of
    the barrier and the end of the profile beside E3922 (hard walls; finite differences on 2000 nodes).  The profile is the computed one
    (profile.json of a Ca2+-bound model; the line profile of a closed site) with the three computed wall positions of wall_points.py
    appended (0.85, 0.80 and 0.75 A from the E3922 oxygen), since the profiles stop 0.90 A from that oxygen."""
    from scipy.interpolate import PchipInterpolator
    from scipy.linalg import eigh_tridiagonal
    from ryr_repro.scattering import HBAR, KB, KCAL_J
    if pdb in CLOSED_FREE:
        line = closed_line(pdb)
        q, e = line["q"], line["E"]
    else:
        stored = np.array(profile(pdb)["record"]["profile"])
        q, e = stored[:, 0], stored[:, 1]                    # the scale of profile.json, on which the wall positions are given
    wall = json.loads((FREE_LINE / "wall" / pdb / "wall.json").read_text())
    rows = sorted(wall["rows"], key=lambda r: r["q_A"])
    assert len(rows) == 3 and rows[0]["q_A"] > q[-1], "wall positions"
    q, e = np.r_[q, [r["q_A"] for r in rows]], np.r_[e, [r["energy_on_profile_scale_kcal_mol"] for r in rows]]
    i, j = _wells(q, e)
    e = e - e[j]                                             # zero: bottom of the E3922 well
    peak = i + int(np.argmax(e[i:j + 1]))
    points = np.column_stack([-q[i:j + 1][::-1], e[i:j + 1][::-1]])
    kbt = KB * temperature
    out = {"id": pdb, "barrier": float(e[peak]), "E3848_well": float(e[i])}
    for iso, mass in MASSES.items():
        m = mass * 0.25
        transmission = thermal(points, m, temperature=temperature)["thermal_transmission"]
        grid = np.linspace(q[peak], q[-1], 2000)
        pot = PchipInterpolator(q, e)(grid)
        step = (grid[1] - grid[0]) * 1e-10
        kinetic = HBAR ** 2 / (2 * m * step ** 2) / KCAL_J
        inner = pot[1:-1]
        levels = eigh_tridiagonal(inner + 2 * kinetic, -kinetic * np.ones(len(inner) - 1), select="i", select_range=(0, 11))[0]
        Q = float(np.exp(-levels / kbt).sum())
        rate = kbt * KCAL_J / (2 * np.pi * HBAR) * transmission / Q
        weights = np.exp(-levels / kbt) / Q
        out[iso] = {"transmission": float(transmission), "lowest_level": float(levels[0]), "top_above_lowest_level": float(e[peak] - levels[0]),
                    "levels_below_top": int((levels < e[peak]).sum()), "population_lowest_level": float(weights[0]), "Q": Q,
                    "rate_per_s": float(rate), "time_s": float(1 / rate), "time_ps": float(1e12 / rate), "time_years": float(1 / rate / 3.156e7)}
    return out


CHARGES = RESULTS / "pdb_survey" / "qm_charges"         # point-charge boundary test


def _rule_class(dE):
    """The classes of bound_rule: strong (dE <= -15 kcal/mol), moderate (-15 < dE <= -5), none (dE > -5)."""
    return "strong" if dE <= -15 else "moderate" if dE <= -5 else "none"


def point_charges():
    """The Ca2+-bound models with the atoms of the four residues that contribute atoms to the quantum region added as point charges
    in two boundary schemes: 'rc' (charge of each boundary atom spread evenly onto its bonded neighbours; unlike the
    redistributed-charge scheme of Lin & Truhlar 2005, which places it at the bond midpoints) and 'z2' (charges of the boundary atoms and their
    bonded neighbours deleted: the Z2 scheme of Lin & Truhlar 2005).  dE with the proton 1.0 A from either oxygen;
    the paper's value on the same definition is forces.json, else the profile points (two_state 'dE_fixed').  Returns per-model rows, and per
    scheme: change (min, max of scheme minus paper), flips (sign changes), same_class (every model keeps the bound_rule class of its
    preference), and cut: the smallest facing-oxygen distance at or above which every model
    prefers E3848 in both schemes, with below (the largest facing distance under it).  None if a scheme is missing."""
    rows = {}
    for pdb in BOUND:
        paths = {s: CHARGES / s / pdb / "deposited" / "energy_cpu.json" for s in ("rc", "z2")}
        if not all(p.exists() for p in paths.values()):
            return None
        f = force_change(pdb)
        paper = f["dE"] if f is not None else two_state(pdb)["dE_fixed"]
        pref = preference(pdb)
        rows[pdb] = {"paper": paper, "class": _rule_class(pref["dE"]), "facing": pref["pair_E3848"], "state": pref["state"],
                     **{s: json.loads(p.read_text())["dE_kcal_mol"] for s, p in paths.items()}}
    out = {"rows": rows}
    for s in ("rc", "z2"):
        change = [r[s] - r["paper"] for r in rows.values()]
        out[s] = {"change": (min(change), max(change)), "flips": [pdb for pdb, r in rows.items() if np.sign(r[s]) != np.sign(r["paper"])],
                  "same_class": all(_rule_class(r[s]) == r["class"] for r in rows.values())}
    gated = sorted(rows.values(), key=lambda r: -r["facing"])
    passing = 0
    while passing < len(gated) and gated[passing]["rc"] < 0 and gated[passing]["z2"] < 0:
        passing += 1
    out["cut"] = gated[passing - 1]["facing"]
    out["below"] = gated[passing]["facing"] if passing < len(gated) else None
    return out


def free(ids=None):
    """Closed sites without an ion (run_free.py): which glutamate holds the proton.  Returns (rows, summary, status) for CLOSED_FREE or for ids.

    Row: id, OO, dE = lowest of the four proton positions on E3848 minus lowest of the four on E3922 (kcal/mol; positive, E3922 preferred),
    margin = lowest position on E3848 minus highest position on E3922 (positive when every position on E3922 lies below every position on
    E3848), mean = difference of the means over the positions, positions = finished positions, gap = smallest orbital gap (hartree).
    Status: 'real' when every structure of CLOSED_FREE is finished, 'prov' when some are, 'ph' when none is.
    """
    rows, ids = [], tuple(ids or CLOSED_FREE)
    for pdb in ids:
        path = QM / "free" / pdb / "free.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        done = [r for r in record["rows"] if "energy_kcal_mol" in r]
        e = {name: sorted(r["energy_kcal_mol"] for r in done if r["residue"] == name) for name in ("E3848", "E3922")}
        rows.append({"id": pdb, "OO": record["OO_A"], "dE": record["dE_kcal_mol"], "margin": e["E3848"][0] - e["E3922"][-1],
                     "mean": float(np.mean(e["E3848"]) - np.mean(e["E3922"])), "positions": len(done), "best": record["best"],
                     "gap": min(r["aufbau_gap_Eh"] for r in done if r.get("aufbau_gap_Eh") is not None)})
    values = np.array([r["dE"] for r in rows])
    summary = {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0, "n": int(len(values)),
               "low": float(values.min()), "high": float(values.max())} if len(values) else None
    return rows, summary, "real" if len(rows) == len(ids) else ("prov" if rows else "ph")
