"""PyMOL render of the whole human RyR2 channel for Figure 1A (deposited coordinates of 7UA4): side view
along the diagonal between two protomers, turned on its side (LYING) so that the four-fold axis is horizontal, the cytosolic part on the
right and the membrane part on the left; the channel is then taller than wide, and the Ca2+ activation site of protomer A lies on the near
side, above the axis.

Run by the stage 'render' (python -m pymol -cq render_overview_human.py, working folder RESULTS/render).
Writes overview_7UA4.png and overview_render_human.json (size of the image, scale and the pixel position of the site).
"""
import json
import os
from pathlib import Path

import numpy as np
from pymol import cmd

HERE = Path.cwd()
BUILD = Path(os.environ.get("RYR_RENDER") or HERE / "build")
FILES = Path(os.environ["RYR_SURVEY"]) / "files"          # downloaded mmCIF files (stage survey)
PDB = "7UA4"
A, B, T = 3848, 3922, 4931                  # human numbering
TM = "4485-4900"                            # transmembrane part: at the bottom of the view
TURN = -45.0                                # degrees by which the site is turned from the line of sight (-45: the diagonal; site above the axis)
LYING = True                                # four-fold axis horizontal, cytosolic part on the right
TILT = 0.0                                  # degrees by which the line of sight is raised toward the cytosolic side (the channel then
                                            # looks about as tall as wide, and little protein lies over the site)
FOV = 20.0
WIDTH = 1500


def unit(v):
    return v / np.linalg.norm(v)


def xyz(selection):
    return np.array(cmd.get_coords(selection))


def main():
    cmd.bg_color("white")
    for name, value in (("orthoscopic", 1), ("field_of_view", FOV), ("ray_opaque_background", 0), ("ray_trace_mode", 0),
                        ("ray_shadows", 1), ("ambient", 0.30), ("direct", 0.70), ("specular", 0.25), ("shininess", 25), ("light_count", 2),
                        ("depth_cue", 1), ("ray_trace_fog", 0.80), ("fog_start", 0.0), ("ray_shadow_decay_factor", 0.1), ("antialias", 2), ("cartoon_sampling", 5), ("label_size", 0)):       # no outlines: they fill the image at this scale
        cmd.set(name, value)
    cmd.load(str(FILES / PDB / f"{PDB}.cif.gz"), "m")
    cmd.remove("m and hydro")
    chains = [c for c in cmd.get_chains("m and polymer") if cmd.count_atoms(f"m and chain {c} and name CA") > 3000]      # the four RyR2 protomers
    assert len(chains) == 4, chains
    ryr = "m and chain " + "+".join(chains)
    centroids = np.array([xyz(f"m and chain {c} and name CA").mean(axis=0) for c in chains])
    center = centroids.mean(axis=0)
    axis = np.linalg.svd(centroids - center)[2][-1]
    whole = xyz(f"{ryr} and name CA")
    if (xyz(f"{ryr} and resi {TM} and name CA").mean(axis=0) - whole.mean(axis=0)) @ axis > 0:
        axis = -axis                                                             # transmembrane part at the bottom
    ion = xyz(f"m and resn CA and (all within 4.2 of (m and chain A and resi {A}+{B} and name OE1+OE2))")[0]
    radial = ion - center
    toward = unit(radial - (radial @ axis) * axis)                               # from the axis to the site
    side = np.cross(axis, toward)
    angle = np.radians(TURN)
    level = np.cos(angle) * toward - np.sin(angle) * side
    view = np.cos(np.radians(TILT)) * level + np.sin(np.radians(TILT)) * axis     # line of sight (toward the viewer), from above the cytosolic side
    up = unit(axis - (axis @ view) * view)
    axes = (np.cross(up, view), up, view)                                        # camera x (right), y (up), z (toward the viewer)
    if LYING:                                                                    # turned by 90 degrees in the plane of the image: cytosol to the right
        axes = (up, -np.cross(up, view), view)
    assert (ion - center) @ axes[2] > 0                                          # site on the near side
    everything = xyz("m and polymer and name CA") - center
    x, y, z = everything @ axes[0], everything @ axes[1], everything @ axes[2]      # z: depth, for the slab of the depth fade
    origin = center + axes[0] * (x.max() + x.min()) / 2 + axes[1] * (y.max() + y.min()) / 2
    half_width, half_height = 0.52 * (x.max() - x.min()), 0.53 * (y.max() - y.min())
    size = (WIDTH, int(round(WIDTH * half_height / half_width)))
    distance = half_height / np.tan(np.radians(FOV / 2))
    scale = (size[1] / 2) / half_height                                          # pixels per angstrom

    cmd.hide("everything")
    cmd.show("cartoon", "m and polymer")
    cmd.color("grey80", "m")
    cmd.color("grey55", "m")                                                     # one grey; the depth fade lightens the far side
    cmd.set_view([*np.column_stack(axes).flatten(), 0, 0, -distance, *origin, distance - float(z.max()) - 8, distance - float(z.min()) + 8, FOV])       # positive: orthoscopic (a negative value switches to perspective)
    if not os.environ.get("OVERVIEW_RECORD_ONLY"):
        cmd.png(str(BUILD / f"overview_{PDB}.png"), width=size[0], height=size[1], dpi=300, ray=1)

    def px(point):
        rel = np.asarray(point) - origin
        return [float(size[0] / 2 + float(rel @ axes[0]) * scale), float(size[1] / 2 - float(rel @ axes[1]) * scale)]

    record = {"pdb": PDB, "size": [int(v) for v in size], "half_height_A": float(half_height), "px_per_A": float(scale), "turn_deg": TURN, "tilt_deg": TILT, "lying": LYING, "site_px": px(ion),
              "protomers": list(chains), "tm_px": [px(center + axis * float(v))[1] for v in np.percentile((xyz(f"{ryr} and resi {TM} and name CA") - center) @ axis, [5, 95])]}
    (BUILD / "overview_render_human.json").write_text(json.dumps(record), encoding="utf-8", newline="\n")
    print(record)


main()
