"""PyMOL renders of the Ca2+-activation site in two structures of human RyR2 (deposited coordinates): Figure 1B,C.

  7UA3  closed, no Ca2+        7UA4  open, Ca2+ bound
Structures are superposed on the site region of 7UA4 and drawn in one orientation.  The ion is taken by its distance from the site, whatever
its chain identifier.  (Copy of render_survey.py, which renders the mouse series.)
Run from paper_figures:  .venv-fig/Scripts/python.exe -m pymol -cq render_series_human.py
Writes build/survey_<id>.png and build/survey_render_human.json.
"""
import os
import json
from pathlib import Path

import numpy as np
from pymol import cmd

HERE = Path.cwd()
BUILD = Path(os.environ.get("RYR_RENDER") or HERE / "build")
FILES = Path(os.environ["RYR_SURVEY"]) / "files"          # downloaded mmCIF files (stage survey)
SERIES = ("7UA4", "7UA3")                   # reference first
A, B, T = 3848, 3922, 4931                  # human numbering
TEAL, ORANGE, BLUE, CALCIUM, OXYGEN, NITROGEN = "0x1B9E8A", "0xE8833A", "0x3B6FB6", "0xD62839", "0xD9372B", "0x2F4FA8"
FOV = 20.0


def unit(v):
    return v / np.linalg.norm(v)


def atom(obj, resi, name):
    return np.array(cmd.get_coords(f"{obj} and chain A and resi {resi} and name {name}"))[0]


def main():
    cmd.bg_color("white")
    for name, value in (("orthoscopic", 1), ("field_of_view", FOV), ("ray_opaque_background", 0), ("ray_trace_mode", 1),
                        ("ray_trace_gain", 0.06), ("ray_shadows", 0), ("ambient", 0.55), ("direct", 0.45), ("specular", 0.0),
                        ("depth_cue", 0), ("antialias", 2), ("stick_radius", 0.20), ("dash_radius", 0.06), ("dash_gap", 0.28),
                        ("dash_length", 0.30), ("valence", 0), ("label_size", 0), ("cartoon_loop_radius", 0.14)):
        cmd.set(name, value)
    for pdb in SERIES:
        cmd.load(str(FILES / pdb / f"{pdb}.cif.gz"), pdb)
        cmd.remove(f"{pdb} and (hydro or not (all within 45 of ({pdb} and chain A and resi {A} and name CD)))")
        cmd.remove(f"{pdb} and polymer and not chain A")
    region = f"chain A and name CA and (resi {A - 6}-{A + 6} or resi {B - 6}-{B + 6})"   # both glutamates lie on the Central domain
    for pdb in SERIES[1:]:
        cmd.super(f"{pdb} and {region}", f"{SERIES[0]} and {region}")
    ref = SERIES[0]
    ca = np.array(cmd.get_coords(f"{ref} and resn CA and (all within 4 of ({ref} and chain A and resi {B} and name OE1+OE2))"))[0]
    key = np.array([atom(ref, r, n) for r, n in ((A, "CD"), (A, "OE1"), (A, "OE2"), (B, "CD"), (B, "OE1"), (B, "OE2"), (T, "O"), (T, "C"))] + [ca])
    pair = unit(atom(ref, B, "CD") - atom(ref, A, "CD"))
    middle = (atom(ref, B, "CD") + atom(ref, A, "CD")) / 2
    base = unit((middle - ca) - ((middle - ca) @ pair) * pair)
    side, best = np.cross(pair, base), None
    for angle in np.radians(np.arange(-70, 71, 2)):
        up = np.cos(angle) * base + np.sin(angle) * side
        flat = np.column_stack([key @ pair, key @ up])
        gaps = np.linalg.norm(flat[:, None] - flat[None], axis=2)[np.triu_indices(len(flat), 1)]
        if best is None or gaps.min() > best[0]:
            best = (gaps.min(), up)
    axes = (pair, best[1], np.cross(pair, best[1]))
    origin, half_height, size = key.mean(axis=0), 7.0, (1600, 1500)
    distance = half_height / np.tan(np.radians(FOV / 2))
    scale = (size[1] / 2) / half_height
    record = {"size": size, "half_height_A": half_height, "structures": {}}
    for pdb in SERIES:
        site = f"{pdb} and chain A"
        ion = f"({pdb} and resn CA and (all within 4.2 of ({site} and resi {A}+{B} and name OE1+OE2)))"
        cmd.hide("everything", pdb)
        cmd.cartoon("loop", pdb)
        cmd.show("cartoon", f"byres ({site} and polymer within 7 of ({site} and resi {A}+{B}+{T}))")
        cmd.set("cartoon_transparency", 0.55, pdb)
        cmd.color("grey85", pdb)
        for resi, color, names in ((A, TEAL, "CA+CB+CG+CD+OE1+OE2"), (B, ORANGE, "CA+CB+CG+CD+OE1+OE2"), (T, BLUE, "CA+C+O+N")):
            cmd.show("sticks", f"{site} and resi {resi} and name {names}")
            cmd.color(color, f"{site} and resi {resi} and elem C")
        cmd.color(OXYGEN, f"{site} and resi {A}+{B}+{T} and elem O")
        cmd.color(NITROGEN, f"{site} and resi {T} and elem N")
        has_ion = cmd.count_atoms(ion) > 0
        if has_ion:
            cmd.show("spheres", ion)
            cmd.set("sphere_scale", 0.40, ion)
            cmd.color(CALCIUM, ion)
            cmd.distance(f"grip_{pdb}", ion, f"{site} and resi {A}+{B}+{T} and elem O", 2.75, 0)
            cmd.color("grey40", f"grip_{pdb}")
            cmd.hide("labels")
        points = {f"{label}_{name}": atom(pdb, resi, name) for label, resi, names in (("A", A, ("CB", "CD", "OE1", "OE2")), ("B", B, ("CB", "CD", "OE1", "OE2")), ("T", T, ("CA", "O")))
                  for name in names}
        if has_ion:
            points["Ca"] = np.array(cmd.get_coords(ion))[0]
        px = {k: [size[0] / 2 + float((v - origin) @ axes[0]) * scale, size[1] / 2 - float((v - origin) @ axes[1]) * scale] for k, v in points.items()}
        dist = {}
        if has_ion:
            for k in ("A_OE1", "A_OE2", "B_OE1", "B_OE2", "T_O"):
                dist[k] = float(np.linalg.norm(points[k] - points["Ca"]))
        dist["pair"] = float(min(np.linalg.norm(points[f"A_{m}"] - points[f"B_{n}"]) for m in ("OE1", "OE2") for n in ("OE1", "OE2")))
        pair = min(((f"A_{m}", f"B_{n}") for m in ("OE1", "OE2") for n in ("OE1", "OE2")), key=lambda ab: np.linalg.norm(points[ab[0]] - points[ab[1]]))
        for res in ("A", "B"):                                  # nearest carboxylate oxygen of each glutamate to the carbonyl oxygen of T4931
            dist[f"{res}_T"] = float(min(np.linalg.norm(points[f"{res}_{m}"] - points["T_O"]) for m in ("OE1", "OE2")))
        record["structures"][pdb] = {"px": px, "distances_A": dist, "has_ion": has_ion, "pair_atoms": list(pair)}
    cmd.set_view([*np.column_stack(axes).flatten(), 0, 0, -distance, *origin, distance - 14, distance + 14, -FOV])
    for pdb in SERIES:
        cmd.disable("all")
        cmd.enable(pdb)
        if record["structures"][pdb]["has_ion"]:
            cmd.enable(f"grip_{pdb}")
        cmd.png(str(BUILD / f"survey_{pdb}.png"), width=size[0], height=size[1], dpi=300, ray=1)
    (BUILD / "survey_render_human.json").write_text(json.dumps(record), encoding="utf-8", newline="\n")
    print({k: {n: round(v, 2) for n, v in s["distances_A"].items()} for k, s in record["structures"].items()})


main()
