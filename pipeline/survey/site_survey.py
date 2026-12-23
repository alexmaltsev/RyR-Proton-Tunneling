"""Activation-site geometry in every full-length RyR2 cryo-EM entry of the PDB.

For each protomer: the E3849-/E3923-equivalent carboxylate pair distance, the ion (if modelled) and which
oxygens hold it, the neighbouring Gln, and waters at the site. A = E3849-equivalent, B = E3923-equivalent,
T = T4932-equivalent. Numbering is detected per entry (porcine 3849/3923/4932, human 3848/3922/4931,
mouse deposits 3847/3921/4930) and checked by residue type and the His(+2)/Gln(+3) neighbours.
Run:  python -I site_survey.py
"""
import os
import csv
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(os.environ.get("RYR_SURVEY") or Path(__file__).resolve().parent).resolve()
CANDIDATES = [(3849, 3923, 4932), (3848, 3922, 4931), (3847, 3921, 4930)]
KEEP = {"GLU": ("OE1", "OE2", "CD", "CA"), "THR": ("O", "CA"), "GLN": ("OE1", "NE2"), "HIS": ("ND1", "NE2")}
METALS = {"CA", "MG", "MN", "NA", "K"}
GRIP, RELEASED = 3.0, 3.5


def parse(path):
    """Fast reader for the atom_site loop: only site-region side chains, metals and waters."""
    columns, protein, metals, waters = [], {}, [], []
    with gzip.open(path, "rt") as stream:
        in_loop = False
        for line in stream:
            if line.startswith("_atom_site."):
                columns.append(line.strip().split(".")[1]); in_loop = True
                continue
            if not in_loop:
                continue
            if line.startswith("#") or line.startswith("loop_") or line.startswith("_"):
                break
            f = line.split()
            if len(f) < len(columns):
                continue
            if not protein and not metals and not waters:
                ix = {name: i for i, name in enumerate(columns)}
                g, el, at, alt, comp, ch, seq = (ix[k] for k in ("group_PDB", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "auth_asym_id", "auth_seq_id"))
                x, y, z, b, model = ix["Cartn_x"], ix["Cartn_y"], ix["Cartn_z"], ix["B_iso_or_equiv"], ix.get("pdbx_PDB_model_num")
            if model is not None and f[model] != "1":
                continue
            if f[alt] not in (".", "?", "A"):
                continue
            name = f[at].strip('"')
            if f[g] == "ATOM":
                if f[comp] in KEEP and name in KEEP[f[comp]] and f[seq].lstrip("-").isdigit() and 3700 <= int(f[seq]) <= 5100:
                    protein.setdefault((f[ch], int(f[seq])), {"comp": f[comp]})[name] = (float(f[x]), float(f[y]), float(f[z]), float(f[b]))
            elif f[comp] == "HOH":
                waters.append((float(f[x]), float(f[y]), float(f[z])))
            elif f[el].upper() in METALS:
                metals.append((f[el].upper(), float(f[x]), float(f[y]), float(f[z])))
    return protein, metals, np.array(waters).reshape(-1, 3)


def site_numbering(protein, chain):
    best = None
    for a, b, t in CANDIDATES:
        ra, rb, rt = protein.get((chain, a)), protein.get((chain, b)), protein.get((chain, t))
        if not (ra and rb and rt and ra["comp"] == "GLU" and rb["comp"] == "GLU" and rt["comp"] == "THR"):
            continue
        if not all(k in ra for k in ("OE1", "OE2")) or not all(k in rb for k in ("OE1", "OE2")) or "O" not in rt:
            continue
        score = (protein.get((chain, a + 2), {}).get("comp") == "HIS") + (protein.get((chain, b + 3), {}).get("comp") == "GLN")
        if best is None or score > best[0]:
            best = (score, (a, b, t))
    return best[1] if best else None


def analyse(entry):
    protein, metals, waters = parse(HERE / "files" / entry["id"] / f"{entry['id']}.cif.gz")
    chains, numbering = [], None
    for chain in sorted({key[0] for key in protein}):
        triple = site_numbering(protein, chain)
        if not triple:
            continue
        numbering = triple
        a, b, t = triple
        xyz = lambda res, atom: np.array(protein[chain, res][atom][:3])
        ao, bo, to = [xyz(a, n) for n in ("OE1", "OE2")], [xyz(b, n) for n in ("OE1", "OE2")], xyz(t, "O")
        oxygens = ao + bo + [to]
        row = {"chain": chain, "OO": min(float(np.linalg.norm(p - q)) for p in ao for q in bo),
               "B_site": float(np.mean([protein[chain, r][n][3] for r in (a, b) for n in ("OE1", "OE2")]))}
        near = [(min(float(np.linalg.norm(np.array(m[1:]) - o)) for o in oxygens), m) for m in metals]
        near = [n for n in near if n[0] < 4.0]
        if near:
            _, m = min(near)
            p = np.array(m[1:])
            gln = protein.get((chain, b + 3), {})
            row.update(ion=m[0], A=sorted(float(np.linalg.norm(p - o)) for o in ao), B=sorted(float(np.linalg.norm(p - o)) for o in bo),
                       T=float(np.linalg.norm(p - to)), Q=float(np.linalg.norm(p - np.array(gln["OE1"][:3]))) if "OE1" in gln else None)
        if len(waters):
            row["waters"] = int((np.min(np.linalg.norm(waters[:, None] - np.array(oxygens)[None], axis=2), axis=1) < 3.5).sum())
        chains.append(row)
    if not chains:
        return {"id": entry["id"], "class": "site not found"}
    bound = [c for c in chains if "ion" in c]
    out = {"id": entry["id"], "numbering": list(numbering), "protomers": len(chains), "protomers_with_ion": len(bound),
           "OO": float(np.mean([c["OO"] for c in chains])), "OO_range": [min(c["OO"] for c in chains), max(c["OO"] for c in chains)],
           "B_site": float(np.mean([c["B_site"] for c in chains])), "waters_at_site": float(np.mean([c.get("waters", 0) for c in chains])),
           "waters_total": int(len(waters))}
    if bound:
        A, B = np.mean([c["A"] for c in bound], axis=0), np.mean([c["B"] for c in bound], axis=0)
        T = float(np.mean([c["T"] for c in bound]))
        Q = [c["Q"] for c in bound if c.get("Q") is not None]
        out.update(ion=bound[0]["ion"], A=A.tolist(), B=B.tolist(), T=T, Q=float(np.mean(Q)) if Q else None)
        grips_a, grips_b = A[0] < GRIP, B[0] < GRIP
        if grips_a and grips_b:
            out["class"] = "both glutamates hold the ion"
        elif (grips_b or T < GRIP) and A[0] > RELEASED:
            out["class"] = "ion on B/T side, A released"
        elif grips_a and B[0] > RELEASED:
            out["class"] = "ion on A side, B released"
        else:
            out["class"] = "ion nearby, loosely held"
    else:
        out["class"] = "no ion modelled"
    return out


def state(title):
    t = title.lower()
    for word in ("primed", "open", "closed", "inactivated"):
        if word in t:
            return word
    return "?"


def main():
    entries = json.loads((HERE / "entries.json").read_text())
    rows = []
    for entry in entries:
        result = analyse(entry)
        result.update(organism=entry["organism"], resolution=entry["resolution"], state=state(entry["title"]), title=entry["title"],
                      ligands=[l for l in entry["ligands"] if l != "ZN"], citation=entry["citation"], released=entry["released"])
        rows.append(result)
    (HERE / "site_survey.json").write_text(json.dumps(rows, indent=1), encoding="utf-8", newline="\n")
    order = ["ion on B/T side, A released", "ion on A side, B released", "ion nearby, loosely held", "both glutamates hold the ion", "no ion modelled", "site not found"]
    with open(HERE / "site_survey.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "id", "organism", "resolution_A", "state", "ligands", "pair_OO_A", "ion", "A_near", "A_far", "B_near", "B_far", "T_O", "Gln_OE1", "waters_at_site", "title"])
        for name in order:
            group = sorted((r for r in rows if r["class"] == name), key=lambda r: r["resolution"] or 9)
            if not group:
                continue
            print(f"\n== {name} ({len(group)})")
            for r in group:
                ion = f"{r['ion']} A {r['A'][0]:.2f}/{r['A'][1]:.2f} B {r['B'][0]:.2f}/{r['B'][1]:.2f} T {r['T']:.2f}" + (f" Q {r['Q']:.2f}" if r.get("Q") else "") if "ion" in r else ""
                print(f"{r['id']} {r['organism'].split()[0][:5]:5s} {r['resolution'] or 0:4.2f}A {r['state']:7s} OO {r.get('OO', float('nan')):5.2f} {ion:58s} w{r.get('waters_at_site', 0):.0f} [{','.join(r['ligands'])}] {r['title'][:70]}")
                writer.writerow([name, r["id"], r["organism"], r["resolution"], r["state"], " ".join(r["ligands"]), round(r.get("OO", float("nan")), 2), r.get("ion", ""),
                                 *(round(v, 2) for v in (r.get("A") or ["", ""])) , *(round(v, 2) for v in (r.get("B") or ["", ""])),
                                 round(r["T"], 2) if "T" in r else "", round(r["Q"], 2) if r.get("Q") else "", r.get("waters_at_site", ""), r["title"]] if "ion" in r else
                                [name, r["id"], r["organism"], r["resolution"], r["state"], " ".join(r["ligands"]), round(r.get("OO", float("nan")), 2), "", "", "", "", "", "", "", r.get("waters_at_site", ""), r["title"]])


main()
