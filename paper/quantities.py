"""All quantities that the paper reports, computed from one results folder, as a nested dictionary (and flattened to {path: value}).

The selection and the derived quantities follow the modules that generated the manuscript text; every number printed in the abstract,
the main text, the Methods, the figure legends, the Supplementary Methods and the Supplementary Tables is one of these quantities, rounded
as printed (see docs/printed_numbers.csv).

    python paper/quantities.py [RESULTS_FOLDER] [OUT_JSON]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

if len(sys.argv) > 1 and __name__ == "__main__":
    os.environ["RYR_RESULTS"] = str(Path(sys.argv[1]).resolve())
sys.path.insert(0, str(Path(__file__).resolve().parent))
import values as V  # noqa: E402

WORK = (2.7, 2.8)                 # O...O distances at which the transfer is evaluated (Supplementary Methods)
HOLDS = 1.0                       # a barrier of 1 kcal/mol or less does not hold the proton
KB_KCAL = 0.00198720425864083


def _clean(value):
    """JSON-ready copy: numpy scalars and arrays to Python numbers and lists; tuples to lists."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return [_clean(v) for v in value.tolist()]
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _ms(values):
    values = np.asarray(values, dtype=float)
    return {"mean": float(values.mean()), "sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0, "n": int(len(values)),
            "min": float(values.min()), "max": float(values.max())}


def _strip(entry, drop=("q", "E", "points", "spectrum", "record")):
    return {k: v for k, v in entry.items() if k not in drop}




def _survey(out, ctx):
    # survey (Fig. 1D,E; Supplementary Table 1; Supplementary Data 1)
    S = V.survey_stats()
    rows = V.survey_rows()
    ion = [r for r in rows if "ion" in r and r["id"] not in V.FLAGGED]
    out["survey"] = dict(S, T_held=sum(1 for r in ion if r["T"] <= 3.0), both_hold=len(ion) - S["E3848_released"],
                         released_beyond_3_5=sum(1 for r in ion if r["A"][0] > 3.5),
                         rows={r["id"]: {k: r.get(k) for k in ("organism", "resolution", "state", "OO", "A", "B", "T", "Q", "class", "ion")} for r in rows})
    series = {r["id"]: r for r in V.all_rows() if r["id"] in V.SERIES}
    out["series"] = {pdb: {"resolution": series[pdb]["resolution"], "OO": series[pdb]["OO"], "A": series[pdb].get("A"), "B": series[pdb].get("B"),
                           "T": series[pdb].get("T")} for pdb in V.SERIES}
    # the distances drawn in Fig. 1B,C (PyMOL render record), which the text quotes with the figure
    rendered = json.loads((V.RESULTS / "render" / "survey_render_human.json").read_text(encoding="utf-8"))["structures"]
    out["rendered"] = {pdb: rendered[pdb]["distances_A"] for pdb in V.SERIES}
    closed = [r for r in rows if r["id"] in V.CLOSED_FREE]
    out["closed_free_resolution"] = {"min": min(r["resolution"] for r in closed), "max": max(r["resolution"] for r in closed)}
    # spread of the deposited Ca2+-oxygen distances among the open structures (Fig. 1E; quoted with Fig. 4D)
    opened = [r for r in ion if r["state"] == "open"]
    spread = {"E3848": [r["A"][0] for r in opened], "E3922": [r["B"][0] for r in opened], "T4931": [r["T"] for r in opened]}
    out["open_spread"] = {"n": len(opened), **{res: {"min": min(v), "max": max(v), "range": max(v) - min(v)} for res, v in spread.items()},
                          "range": {"min": min(max(v) - min(v) for v in spread.values()), "max": max(max(v) - min(v) for v in spread.values())}}



def _free(out, ctx):
    # closed sites without Ca2+ (Fig. 2B)
    free_rows, free_stats, free_status = V.free()
    assert free_status == "real", "closed Ca2+-free models unfinished"
    out["free"] = {"rows": free_rows, "stats": free_stats, "all": V.free(V.CLOSED_FREE + V.FREE_MOUSE)[0]}



def _bound(out, ctx):
    # Ca2+-bound models (Fig. 2C, Supplementary Table 2)
    pref = {pdb: V.preference(pdb) for pdb in V.BOUND}
    rule_sets = V.bound_rule()                                 # one model per data set

    def rule_summary(rule):
        return {"n": rule["n"], "ordered": rule["ordered"],
                **{group: [{"id": f["id"], "dE": f["dE"], "pair_E3848": f["pair_E3848"]} for f in rule[group]] for group in ("strong", "moderate", "none")},
                "strong_dE": {"min": min(abs(f["dE"]) for f in rule["strong"]), "max": max(abs(f["dE"]) for f in rule["strong"])},
                "strong_pair": {"min": min(f["pair_E3848"] for f in rule["strong"]), "max": max(f["pair_E3848"] for f in rule["strong"])},
                "none_pair": {"min": min(f["pair_E3848"] for f in rule["none"]), "max": max(f["pair_E3848"] for f in rule["none"])}}

    out["preference"] = {pdb: _strip(p) for pdb, p in pref.items()}
    out["rule_sets"] = rule_summary(rule_sets)
    models = {pdb: V.model(pdb) for pdb in V.MODELS}
    out["models"] = {pdb: _strip(m) for pdb, m in models.items()}
    ctx["models"] = models
    states = {pdb: V.two_state(pdb) for pdb in models}
    out["two_state"] = {pdb: dict(s, barrier_table=min(s["barrier_from_E3848"], s["barrier_from_E3922"]) if "barrier_from_E3848" in s else None)
                        for pdb, s in states.items()}
    main = [pref[pdb] for pdb in V.MODELS]
    out["main_models"] = {"preference": {"min": min(abs(p["dE"]) for p in main), "max": max(abs(p["dE"]) for p in main)},
                          "pair_E3922": {"min": min(p["pair_E3922"] for p in main), "max": max(p["pair_E3922"] for p in main)},
                          "pair_E3848": {"min": min(p["pair_E3848"] for p in main), "max": max(p["pair_E3848"] for p in main)}}
    out["ca_removal"] = {pdb: {"with": V.value("dE_fixed", pdb)[0], "without": V.value("dE_no_Ca", pdb)[0]} for pdb in ("7UA4", "26IW", "26IT")}



def _tunneling(out, ctx):
    # tunneling at deposited positions (Fig. 3; Supplementary Table 3)
    models = ctx.get("models") or {pdb: V.model(pdb) for pdb in ("7UA4",)}
    ua4 = models["7UA4"]
    out["ua4"] = {"barrier": ua4["barrier"], "dE": ua4["dE"], "R": ua4["R"], "T_H": ua4["T_H"], "below": ua4["below"], "HD": ua4["HD"],
                  "enhancement": ua4["enhancement"], "T_280": ua4["T_280"], "T_340": ua4["T_340"],
                  "thermal_ratio_280_340": ua4["T_340"] / ua4["T_280"],
                  "classical_ratio_280_340": float(np.exp(ua4["barrier"] / KB_KCAL * (1 / 280.0 - 1 / 340.0)))}
    for kelvin in (280.0, 340.0):        # the other columns of the rows of Supplementary Table 3 at 280 and 340 K
        t = V.transfer(ua4["q"], ua4["E"], temperature=kelvin)
        out["ua4"][f"at_{int(kelvin)}"] = {k: t[k] for k in ("T_H", "below", "HD", "enhancement", "barrier", "drive")}
    # the closed site without Ca2+ and the time to cross (Fig. 3A,C); the lowest level of the proton in the E3922 well of 7UA4
    closed = V.closed_line("7UA3")
    out["closed_7UA3"] = _strip(closed)
    out["crossing"] = {pdb: V.crossing(pdb) for pdb in ("7UA3", "7UA4")}
    out["barrier_ratio_closed_open"] = closed["barrier"] / ua4["barrier"]
    scan_h, _ = V.approach("7UA4")
    out["scan_7UA4"] = [_strip(e) for e in scan_h]
    two_h = [e for e in scan_h if e["barrier"] > HOLDS]
    flat_h = [e for e in scan_h if e["barrier"] <= HOLDS]
    out["scan_7UA4_summary"] = {"held": [e["OO"] for e in two_h], "flat": [e["OO"] for e in flat_h],
                                "flat_max_barrier": max(e["barrier"] for e in flat_h),
                                "below": {"min": min(e["below"] for e in two_h), "max": max(e["below"] for e in two_h)},
                                "HD": {"min": min(e["HD"] for e in two_h), "max": max(e["HD"] for e in two_h)}}



def _relaxed(out, ctx):
    # relaxed-site scan of 7U9Z (Supplementary Table 3; Supplementary Methods)
    relax, _ = V.relaxed()
    rx = {round(e["OO"], 2): e for e in relax}
    rxw = {round(e["OO"], 2): e for e in V.relaxed(functional="wb97x")[0]}
    rxs = {round(e["OO"], 2): e for e in V.relaxed(functional="svp")[0]}
    low, high = rx[WORK[0]], rx[WORK[1]]
    states = [e for e in relax if e.get("dE") is not None and 2.695 <= e["OO"] <= 3.005]
    out["relaxed"] = {str(k): v for k, v in rx.items()}
    out["relaxed_wb97x"] = {str(k): v for k, v in rxw.items()}
    out["relaxed_svp"] = {str(k): v for k, v in rxs.items()}
    out["relaxed_summary"] = {
        "work": list(WORK), "absent_from": max(e["OO"] for e in relax if e["kind"] == "one well on E3848"),
        "thermal_ratio_280_340": sorted(e["T_340"] / e["T_280"] for e in (low, high)),
        "fall_2_7_to_2_8": low["T_H"] / high["T_H"],
        "preference": {"min": min(abs(e["dE"]) for e in states), "max": max(abs(e["dE"]) for e in states)},
        "preference_at": {"min": min(e["OO"] for e in states), "max": max(e["OO"] for e in states)},
        "below": {"min": min(low["below"], high["below"]), "max": max(low["below"], high["below"])},
        "HD": {"min": min(low["HD"], high["HD"]), "max": max(low["HD"], high["HD"])},
        "gain": {"min": min(low["enhancement"], high["enhancement"]), "max": max(low["enhancement"], high["enhancement"])},
        "wb97x_below": {"min": min(rxw[r]["below"] for r in WORK), "max": max(rxw[r]["below"] for r in WORK)},
        "functional_change": {"min": min(abs(rxw[r]["barrier"] - rx[r]["barrier"]) for r in WORK) if all(r in rxw for r in WORK) else None,
                              "max": max(max(abs(rxw[r]["barrier"] - rx[r]["barrier"]), abs(rxs[r]["barrier"] - rx[r]["barrier"])) for r in WORK)},
        "tunneling_fraction_floor": min(min(rx[r]["below"], rxw[r]["below"]) for r in WORK),
        # the level-matched arrangements lie at or below this fraction of the way between the two relaxed arrangements
        "lam_below": float(np.ceil(10 * max(e["lam"] for e in relax if e["kind"] == "level-matched"))) / 10}
    out["across_path"] = {str(k): v for k, v in V.across_path().items()}
    out["across_path_max"] = max(abs(v) for v in V.across_path().values())
    # levels of the proton in the level-matched profiles of the relaxed scan (Supplementary Methods)
    levels = V.relaxed_levels()
    if levels is None:
        raise FileNotFoundError("relaxed levels: closing/relaxed_transfer.json missing or unfinished")
    out["relaxed_levels"] = {str(k): v for k, v in levels.items()}


def _relaxed_sites(out, ctx):
    # the relaxed sites of 7UA4 and 7U9Z before and after the transfer, means over the relaxed O...O distances (Fig. 4B,D; Methods)
    sites = {pdb: V.relaxed_mean(pdb) for pdb in ("7UA4", "7U9Z")}
    out["relaxed_sites"] = sites
    # how far E3922 lies from the reference distance before the transfer (text of Fig. 4D): above its mean, and beyond mean + SD
    mean, sd = V.HARDING["E3922"]
    out["relaxed_sites_E3922_above_reference_mean"] = {pdb: sites[pdb]["before"]["E3922"] - mean for pdb in sites}
    out["relaxed_sites_E3922_beyond_reference_range"] = {pdb: sites[pdb]["before"]["E3922"] - (mean + sd) for pdb in sites}


def _charges(out, ctx):
    # point-charge boundary test (Supplementary Methods)
    pc = V.point_charges()
    if pc is None:
        raise FileNotFoundError("point-charge test: qm_charges/<rc|z2>/<pdb>/deposited/energy_cpu.json missing")
    out["point_charges"] = pc


def _grip(out, ctx):
    # Ca2+ to the nearest carboxylate oxygen of E3922 in the models that prefer E3848 (Supplementary Methods)
    grip = {r["id"]: r["B"][0] for r in V.survey_rows() if "ion" in r}
    pref = {pdb: V.preference(pdb) for pdb in V.BOUND}
    prefer = [pdb for pdb in V.BOUND if pref[pdb]["dE"] <= -5]
    res = {r["id"]: r["resolution"] for r in V.all_rows()}       # the five mouse data sets deposited twice: local refinement, complete map
    pairs = tuple((local, whole) for whole, local in V.DUPLICATE.items())
    out["paired_refinements"] = {"resolution": {pdb: res[pdb] for pair in pairs for pdb in pair},
                                 "local_better_by": sorted(res[whole] - res[local] for local, whole in pairs)}
    out["combined_classes"] = {"resolution": {pdb: res[pdb] for pair in V.COMBINED.items() for pdb in pair},      # 7VML against its two classes
                               "combined_better_by": sorted({round(res[single] - res[both], 2) for single, both in V.COMBINED.items()})}
    out["grip_E3922"] = {"prefer": {"min": min(grip[p] for p in prefer), "max": max(grip[p] for p in prefer), "n": len(prefer)}}



def _forces(out, ctx):
    # forces (Fig. 4A,C; Supplementary Table 4)
    forces = {pdb: V.force_change(pdb) for pdb in V.FORCE_ALL}
    out["forces"] = forces
    # Figure 4A (7UA4) and 4C (the nine Ca2+-bound models): the part of dF on Ca2+ toward the E3922 oxygen, the pull on each carboxylate
    # toward Ca2+ (negative: pushed away) and, for 7UA4, on the carbonyl of T4931
    toward = {pdb: f["dF"]["Ca"] * f["toward"]["E3922 O"] for pdb, f in forces.items()}
    out["forces_toward_E3922"] = toward
    out["forces_7UA4"] = {"Ca_toward_E3922": toward["7UA4"], "E3922": forces["7UA4"]["pull"]["E3922"], "E3848": forces["7UA4"]["pull"]["E3848"],
                          "T4931": forces["7UA4"]["carbonyl"]}
    out["forces_all"] = {"n": len(forces),
                         "Ca_toward_E3922": {"min": min(toward.values()), "max": max(toward.values())},
                         "E3922": {"min": min(f["pull"]["E3922"] for f in forces.values()), "max": max(f["pull"]["E3922"] for f in forces.values())},
                         "E3848": {"min": min(abs(f["pull"]["E3848"]) for f in forces.values()),
                                   "max": max(abs(f["pull"]["E3848"]) for f in forces.values())},
                         "same_directions": all(t > 0 and f["pull"]["E3922"] > 0 and f["pull"]["E3848"] < 0 for t, f in zip(toward.values(), forces.values()))}


def _hydration(out, ctx):
    # relaxed models with water molecules at the ion (main text, Supplementary Methods)
    out["relaxed_models"] = V.relaxed_models()
    for key in ("relaxed_models",):
        if out[key] is None:
            raise FileNotFoundError(f"{key}: result missing or unfinished")


SECTIONS = [("survey", _survey), ("free", _free), ("bound", _bound), ("tunneling", _tunneling),
            ("relaxed", _relaxed), ("relaxed_sites", _relaxed_sites), ("forces", _forces), ("hydration", _hydration), ("charges", _charges),
            ("grip", _grip)]


def compute():
    """Every section that the results folder allows; the sections that cannot be computed are listed under '_missing' with the reason."""
    out, ctx, missing = {}, {}, {}
    for name, function in SECTIONS:
        part = {}
        try:
            function(part, ctx)
        except Exception as error:          # a stage that has not been run: report and continue with the other sections
            missing[name] = f"{type(error).__name__}: {error}"
            continue
        out.update(part)
    out["_missing"] = missing
    return _clean(out)


def flatten(tree, prefix=""):
    """{dotted path: number} for every number of the nested dictionary (booleans and strings are left out)."""
    flat = {}
    if isinstance(tree, dict):
        for key, value in tree.items():
            flat.update(flatten(value, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(tree, list):
        for i, value in enumerate(tree):
            flat.update(flatten(value, f"{prefix}[{i}]"))
    elif isinstance(tree, (int, float)) and not isinstance(tree, bool) and tree is not None:
        flat[prefix] = float(tree)
    return flat


if __name__ == "__main__":
    result = compute()
    target = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("quantities.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    print(f"{len(flatten(result))} numbers written to {target} (results folder {V.RESULTS})")
