"""Supplementary Data 1 and the CSV versions of Supplementary Tables 1-4, from one results folder.

    python paper/datasets.py RESULTS_FOLDER OUT_FOLDER

Supplementary Data 1        every entry of the search of 12 November 2026 with the geometry of its Ca2+ activation site (stage 'survey')
Supplementary Tables 1-4    the numbers of the tables (survey, models, tunneling, forces), formatted as printed
"""
import csv
import io
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["RYR_RESULTS"] = str(Path(sys.argv[1]).resolve())
sys.path.insert(0, str(Path(__file__).resolve().parent))
import values as V  # noqa: E402

RENAME = (("E3849", "E3848"), ("E3923", "E3922"), ("T4932", "T4931"), ("E4933", "E4932"))
CLASSES = ["both glutamates hold the ion", "ion nearby, loosely held", "ion on B/T side, A released", "no ion modelled"]
CLASS_TEXT = {"ion on B/T side, A released": "ion on E3923-eq/Thr side, E3849-eq released"}


def citation(row):
    # Depositors from _audit_author.name in the archived mmCIF files.
    pdb = row["id"]
    if pdb in "26IO 26IP 26IQ 26IR 26IS 26IT 26IU 26IV 26IW 26IX".split():
        authors = "Y. Otori, S. Takeuchi, H. Ogawa"
    elif pdb in {"8DTY", "8DTZ", "8DVV"}:
        authors = "K. A. Iyer, Y. Hu, T. Murayama, M. Samso"
    else:
        return row["citation"]
    deposited = 2026 if pdb.startswith("26") else 2022
    return f"{authors} ({deposited}). {row['title']}. Protein Data Bank, {pdb}. https://doi.org/10.2210/pdb{pdb}/pdb"


def num(value, digits=1, sign=False):
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace("-", "−")


def sci(value):
    mantissa, exponent = f"{value:.1e}".split("e")
    return f"{mantissa} × 10^{int(exponent)}".replace("-", "−")


def short(value):
    """Round to two decimals and drop trailing zeros, as in the original dataset (2.70 -> 2.7)."""
    return "" if value is None else repr(round(float(value), 2)).rstrip("0").rstrip(".") if round(float(value), 2) != int(round(float(value), 2)) else str(round(float(value), 2))


def renamed(text):
    for a, b in RENAME:
        text = text.replace(a, b)
    return text


def csv_text(header, rows):
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(rows)
    return buffer.getvalue()


def dataset_s1():
    rows = sorted(V.all_rows(), key=lambda r: (CLASSES.index(r["class"]), r["resolution"] if r["resolution"] is not None else 99))
    out, used = [], {r["id"] for r in V.survey_rows()}
    for r in rows:
        ion = "ion" in r
        out.append([r["id"], r["organism"], short(r["resolution"]), r["state"], " ".join(r["ligands"]), "/".join(str(n) for n in r["numbering"]),
                    short(r["OO"]) if "OO" in r else "", r.get("ion", ""),
                    *( [short(r["A"][0]), short(r["A"][1]), short(r["B"][0]), short(r["B"][1]), short(r["T"]), short(r.get("Q"))] if ion else [""] * 6),
                    CLASS_TEXT.get(r["class"], r["class"]), "yes" if V.passes(r) else "no", "yes" if r["id"] in used else "no",
                    "impossible ion-oxygen distance" if r["id"] in V.FLAGGED else "", r["released"], citation(r), r["title"]])
    header = ["PDB", "organism", "resolution_A", "state_in_title", "ligands", "site_numbering_A_B_T", "pair_OO_A", "ion", "E3849eq_O_to_ion_near_A",
              "E3849eq_O_to_ion_far_A", "E3923eq_O_to_ion_near_A", "E3923eq_O_to_ion_far_A", "T4932eq_O_to_ion_A", "Gln_OE1_to_ion_A", "coordination_class",
              "passes_3.5A_rule", "used_in_this_study", "flag", "released", "citation", "title"]
    return renamed(csv_text(header, out))


def table_s1():
    species = {"Mus musculus": "Mouse", "Homo sapiens": "Human", "Sus scrofa": "Pig"}
    state = {"closed": "Closed", "open": "Open"}
    order = sorted(V.survey_rows(), key=lambda r: (["Mus musculus", "Homo sapiens", "Sus scrofa"].index(r["organism"]) if r["organism"] in species else 9, r["id"]))
    rows = []
    for r in order:
        ion = "ion" in r
        rows.append([r["id"] + ("†" if r["id"] in V.FLAGGED else ""), species.get(r["organism"], r["organism"]), f"{r['resolution']:.2f}", state[r["state"]],
                     r.get("ion", "–").replace("CA", "Ca").replace("MG", "Mg"), f"{r['OO']:.2f}",
                     f"{r['A'][0]:.2f}, {r['A'][1]:.2f}" if ion else "–", f"{r['B'][0]:.2f}, {r['B'][1]:.2f}" if ion else "–", f"{r['T']:.2f}" if ion else "–",
                     "No ion" if not ion else "Both hold" if r["A"][0] <= 3.0 and r["B"][0] <= 3.0 else "E3848 released" if r["B"][0] <= 3.0 else "E3922 released",
                     citation(r)])
    return csv_text(["PDB", "Species", "Res. (Å)", "State", "Ion", "O···O (Å)", "E3848 O–ion (Å)", "E3922 O–ion (Å)", "T4931 O–ion (Å)", "Site", "Citation"], rows)


def table_s2():
    by = {r["id"]: r for r in V.survey_rows()}
    pref = {pdb: V.preference(pdb) for pdb in V.BOUND}
    models = {pdb: V.model(pdb) for pdb in V.MODELS}
    removal = {pdb: f"{num(V.value('dE_fixed', pdb)[0], sign=True)} → {num(V.value('dE_no_Ca', pdb)[0], sign=True)}" for pdb in ("26IW", "26IT", "7UA4")}

    def barrier(m):
        if not (m["E3848_well"] and m["E3922_well"]):
            return "none (single well)"
        state = V.two_state(m["id"])
        return num(min(state["barrier_from_E3848"], state["barrier_from_E3922"]), 2)

    def fixed_row(pdb):
        f = pref[pdb]
        return [pdb, V.LABEL[pdb], f"{by[pdb]['resolution']:.2f}", f"{f['R']:.2f}", f"{f['pair_E3848']:.2f}", f"{f['pair_E3922']:.2f}",
                num(f["dE"], sign=True), "–", removal.get(pdb, "–")]

    def profile_row(pdb):
        m = models[pdb]
        return [pdb, m["label"], f"{m['resolution']:.2f}", f"{m['R']:.2f}", f"{m['pair_E3848']:.2f}", f"{m['pair_E3922']:.2f}", num(m["dE"], sign=True),
                barrier(m), removal.get(pdb, "–")]

    rows = [profile_row(pdb) for pdb in V.MODELS] + [fixed_row(pdb) for pdb in V.FIXED + V.SURVEY_OPEN]
    labels = {"7UA5": "human, dephosphorylated, closed, no Ca2+", "7U9X": "human RyR2-R2474S, PKA-phosphorylated, closed, no Ca2+",
              "7U9T": "human, PKA-phosphorylated, closed, with calmodulin, no Ca2+", "7U9Q": "human, PKA-phosphorylated, closed, no Ca2+",
              "7UA3": "human RyR2-R2474S, PKA-phosphorylated, closed, with calmodulin, no Ca2+", "26IU": "mouse, closed, no Ca2+ (local refinement)"}
    for r in V.free(V.CLOSED_FREE + V.FREE_MOUSE)[0]:
        rows.append([r["id"], labels[r["id"]], f"{by[r['id']]['resolution']:.2f}", f"{r['OO']:.2f}", "–", "–",
                     num(r["dE"], sign=True), "–", "–"])
    return csv_text(["Model", "Structure", "Res. (Å)", "O···O (Å)", "Ca2+–O, E3848 (Å)", "Ca2+–O, E3922 (Å)", "ΔE (kcal/mol)", "Barrier (kcal/mol)",
                     "ΔE, Ca2+ bound → removed (kcal/mol)"], rows)


def table_s3():
    ua4 = V.model("7UA4")
    rows = []
    for kelvin in (280.0, 310.0, 340.0):
        t = V.transfer(ua4["q"], ua4["E"], temperature=kelvin)
        rows.append(["7UA4, deposited", f"{ua4['R']:.2f}", f"{kelvin:.0f}", num(t["drive"]), num(t["barrier"], 2), sci(t["T_H"]), num(t["below"]),
                     num(t["enhancement"])])
    for entry in V.approach("7UA4")[0]:
        if entry["barrier"] > 0.05:
            rows.append(["7UA4, scan", f"{entry['OO']:.2f}", "310", num(entry["drive"]), num(entry["barrier"], 2), sci(entry["T_H"]), num(entry["below"]),
                         num(entry["enhancement"])])
        else:
            rows.append(["7UA4, scan", f"{entry['OO']:.2f}", "310", num(entry["drive"]), "none", "–", "–", "–"])
    relax = V.relaxed()[0]
    single = max(e["OO"] for e in relax if e["kind"] == "one well on E3848")
    wb97x = [e for e in V.relaxed(functional="wb97x")[0] if e["other"]]
    for label, scan in (("7U9Z, relaxed", relax), ("7U9Z, relaxed, ωB97X", wb97x)):
        for entry in sorted(scan, key=lambda e: -e["OO"]):
            if entry["OO"] < single:
                continue
            flag = "" if entry["tzvp"] or "T_H" not in entry else "†"
            drive = num(abs(entry["dE"])) if entry["dE"] is not None and "ωB97X" not in label else "–"
            cells = ([num(entry["barrier"], 2), sci(entry["T_H"]), num(entry["below"]), num(entry["enhancement"])]
                     if "T_H" in entry else ["none", "–", "–", "–"])
            rows.append([label + flag, f"{entry['OO']:.2f}", "310", drive] + cells)
    return csv_text(["Model", "O···O (Å)", "T (K)", "Drive (kcal/mol)", "Barrier (kcal/mol)", "Thermal transmission", "Tunneling fraction (%)",
                     "Gain"], rows)


def table_s4():
    rows = []
    for pdb in V.FORCE_ALL:
        f = V.force_change(pdb)
        rows.append([pdb, f"{f['species']}, {f['state']}", f"{f['dF']['E3848 O']:.1f}", f"{f['dF']['E3922 O']:.1f}", f"{f['dF']['Ca']:.1f}",
                     f"{f['dF']['T4931 O']:.1f}", num(f["toward"]["E3922 O"], 2, sign=True), num(f["toward"]["T4931 O"], 2, sign=True),
                     num(f["pull"]["E3922"], sign=True), num(f["pull"]["E3848"], sign=True)])
    return csv_text(["Model", "State", "|ΔF|, E3848 O", "|ΔF|, E3922 O", "|ΔF|, Ca2+", "|ΔF|, T4931 O", "Direction, E3922 O",
                     "Direction, T4931 O", "Pull, E3922", "Pull, E3848"], rows)


OUTPUTS = {"datasets/SupplementaryData1_site_survey_60_structures.csv": dataset_s1, "tables/SupplementaryTable1_survey.csv": table_s1,
           "tables/SupplementaryTable2_models.csv": table_s2, "tables/SupplementaryTable3_tunneling.csv": table_s3,
           "tables/SupplementaryTable4_forces.csv": table_s4}


def main():
    out = Path(sys.argv[2])
    for name, make in OUTPUTS.items():
        target = out / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(make(), encoding="utf-8", newline="\n")
        print("wrote", target)


if __name__ == "__main__":
    main()
