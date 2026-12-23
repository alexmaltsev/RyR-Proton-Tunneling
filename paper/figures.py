"""Figures 1-4 of the paper from a results folder (the shipped reference results or a fresh run).

    python paper/figures.py RESULTS_FOLDER OUT_FOLDER [1 2 3 4]

Derived from the script that drew the figures of the manuscript; the changes are the folders (results, PyMOL renders in RESULTS/render,
output), and the removal of everything that the figures of the paper do not use.
"""
import json
import os
import sys
from pathlib import Path

if __name__ == "__main__":
    os.environ["RYR_RESULTS"] = str(Path(sys.argv[1]).resolve())
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, ConnectionPatch, Ellipse, FancyBboxPatch, Patch, Rectangle
from scipy.interpolate import PchipInterpolator

import figure_survey as survey  # noqa: E402
import values as V  # noqa: E402
from figstyle import *  # noqa: E402,F403

OUT = Path(sys.argv[2]).resolve() if __name__ == "__main__" and len(sys.argv) > 2 else Path("figures").resolve()
BUILD = V.RESULTS / "render"                     # PyMOL renders of Figure 1A-C (stage 'render')

plt.rcParams.update({"font.size": 10.5, "axes.labelsize": 10.5, "xtick.labelsize": 9.75, "ytick.labelsize": 9.75, "legend.fontsize": 9.3,
                     "axes.linewidth": 0.9, "xtick.major.width": 0.9, "ytick.major.width": 0.9, "xtick.minor.width": 0.9,
                     "ytick.minor.width": 0.9, "xtick.major.size": 3.75, "ytick.major.size": 3.75, "xtick.minor.size": 3.0,
                     "ytick.minor.size": 3.0, "lines.linewidth": 2.25, "lines.markeredgewidth": 1.5, "patch.linewidth": 1.5,
                     "hatch.linewidth": 1.5})
DIVIDER = dict(color=INK, lw=0.9, ls=(0, (4, 2.5)), zorder=1)       # dashed line between two regions of a plot (replaces the shading)


def grow_below(fig, extra):
    """Make the figure taller by extra inches, the room added below: everything drawn keeps its size and its distance from the top.
    Returns the new height (inches)."""
    width, old = fig.get_size_inches()
    new = old + extra
    spots = [ax.get_position() for ax in fig.axes]
    fig.set_size_inches(width, new)
    for ax, spot in zip(fig.axes, spots):
        ax.set_position((spot.x0, (spot.y0 * old + extra) / new, spot.width, spot.height * old / new))
    for text in fig.texts:
        x, y = text.get_position()
        text.set_position((x, (y * old + extra) / new))
    return new


def panel_label(fig, x, y, letter):
    fig.text(x, y, letter.upper(), fontsize=15, fontweight="bold", va="top", ha="left", color=INK)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{suffix}", facecolor="white")
    plt.close(fig)
    print("saved", name)


def minus(value, digits=1, sign=True):
    text = f"{value:+.{digits}f}" if sign else f"{value:.{digits}f}"
    return text.replace("-", "−")


# ------------------------------------------------------------------------------------------------ scheme pieces
def site(ax, cx, cy, s=0.62, ion=True, proton="E3922", spread=1.55, hold=("E3922",), ion_shift=(0.0, 0.0), thr_drop=0.0, fontsize=8.4,
         box=(1.55, 0.90), rows=0.40, radius=0.36, bond=None, threonine=True):
    """One state of the site: E3848 (left), E3922 (right), T4931 (below), Ca2+ and the proton.
    box: width and height of the residue boxes and rows: distance between the two lines of text in a box (both in units of s);
    radius: radius of the Ca2+ circle.  The defaults are the earlier geometry; larger text needs taller boxes.
    bond: draw the hydrogen bond between the glutamates (default: when they are close, spread < 1.9).
    ion: True, False, "deleted" (no ion at the site: a dashed, crossed circle without lines to the residues) or "optional" (the ion is
    there or not: a dashed, unfilled circle with dotted lines to the residues);
    proton: "E3922", "E3848" or "both" (a dashed proton at each glutamate, the boxes with the residue name only);
    threonine: False leaves T4931 out (Figure 2, where the two glutamates and the ion carry the message)."""
    left, right = np.array((cx - spread * s, cy + 0.95 * s)), np.array((cx + spread * s, cy + 0.95 * s))
    bottom = np.array((cx, cy - (1.85 + thr_drop) * s))
    calcium = np.array((cx + ion_shift[0] * s, cy + (-0.40 + ion_shift[1]) * s))
    both = proton == "both"
    boxes = [("E3848", left, TEAL, TEAL_LIGHT, None if both else ("COOH" if proton == "E3848" else "COO$^-$")),
             ("E3922", right, ORANGE, ORANGE_LIGHT, None if both else ("COOH" if proton == "E3922" else "COO$^-$"))]
    if threonine:
        boxes.append(("T4931", bottom, BLUE, BLUE_LIGHT, "C=O"))
    if ion is True or ion == "optional":
        for name, point, *_ in boxes:
            held = ion is True and name in hold
            ax.plot(*zip(calcium, point), color=INK if held else GREY, lw=2.25 if held else 1.05, ls="-" if held else (0, (2.2, 1.8)), zorder=1,
                    solid_capstyle="round")
    if (spread < 1.9) if bond is None else bond:
        ax.plot(*zip(left, right), color=PURPLE, lw=1.35, ls=(0, (2.2, 1.8)), zorder=1)
    width, height = box[0] * s, box[1] * s
    for name, point, color, fill, group in boxes:
        ax.add_patch(FancyBboxPatch(point - (width / 2, height / 2), width, height, boxstyle=f"round,pad=0,rounding_size={0.16 * s}", fc=fill, ec=color,
                                    lw=1.35, zorder=3))
        if group is None:
            ax.text(point[0], point[1], name, fontsize=fontsize, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
            continue
        ax.text(point[0], point[1] + (rows / 2 - 0.01) * s, name, fontsize=fontsize, fontweight="bold", color=INK, ha="center", va="center", zorder=4)
        ax.text(point[0], point[1] - (rows / 2 + 0.01) * s, group, fontsize=fontsize - 0.45, color=INK, ha="center", va="center", zorder=4)
    if ion is True:
        ax.add_patch(Circle(calcium, radius * s, fc=CALCIUM, ec=INK, lw=0.75, zorder=4))
        ax.text(*calcium, CA, fontsize=fontsize - 1.8, color="white", ha="center", va="center", zorder=5, fontweight="bold")
    elif ion == "optional":                                                      # the ion is at the site or not (the model of Figure 2A)
        ax.add_patch(Circle(calcium, radius * s, fc="white", ec=CALCIUM, lw=1.2, ls=(0, (2, 1.5)), zorder=4))
        ax.text(*calcium, CA, fontsize=fontsize - 1.8, color=CALCIUM, ha="center", va="center", zorder=5, fontweight="bold")
    elif ion == "deleted":                                                       # as the crossed ion of the schematic of Figure 1B
        r = radius * s
        ax.add_patch(Circle(calcium, r, fc="white", ec=CALCIUM, lw=1.05, ls=(0, (2, 1.5)), zorder=4))
        ax.text(*calcium, CA, fontsize=fontsize - 1.8, color=CALCIUM, alpha=0.6, ha="center", va="center", zorder=5)
        for sign in (1, -1):
            ax.plot([calcium[0] - 0.71 * r, calcium[0] + 0.71 * r], [calcium[1] - sign * 0.71 * r, calcium[1] + sign * 0.71 * r], color=CALCIUM,
                    lw=1.2, zorder=6, solid_capstyle="round")
    offset = (box[0] / 2 + 0.245) * s                                         # the proton sits just outside the box of its glutamate
    spots = {"E3848": left + (offset, 0), "E3922": right - (offset, 0)}
    spot = spots["E3848"] if proton == "E3848" else spots["E3922"]
    for name in (("E3848", "E3922") if both else (("E3848",) if proton == "E3848" else ("E3922",))):
        if both:
            ax.add_patch(Circle(spots[name], 0.19 * s, fc="white", ec=INK, lw=1.05, ls=(0, (2, 1.5)), zorder=5))
        else:
            ax.add_patch(Circle(spots[name], 0.19 * s, fc="white", ec=INK, lw=1.05, zorder=5))
        ax.text(*spots[name], "H", fontsize=fontsize - 2.1, color=INK, ha="center", va="center", zorder=6)
    return {"E3848": left, "E3922": right, "T4931": bottom, "Ca": calcium, "H": spot}


def inch_axes(fig, x, y, w, h):
    """A blank axes whose data units are inches (x, y, w, h in inches from the lower left corner of the figure)."""
    figure_width, figure_height = fig.get_size_inches()
    return blank(fig, (x / figure_width, y / figure_height, w / figure_width, h / figure_height), xlim=(0, w), ylim=(0, h), equal=True)


SITE_1F = dict(box=(1.40, 1.0), rows=0.48, radius=0.40)                         # the boxes of Figure 1F
SITE_1F_UNIT = 0.68 * 2.62 / 6.0                                                # and their size in inches (s of Figure 1F)


def mechanism(fig, bounds):
    """Figure 1F: the proposed sequence, drawn as four states of the site."""
    x0, y0, w, h = bounds
    figure_width, figure_height = fig.get_size_inches()
    span = 6.0
    ax = blank(fig, bounds, xlim=(0, span * w * figure_width / (h * figure_height)), ylim=(0, span), equal=True)
    total = ax.get_xlim()[1]
    cy, s = 2.95, 0.68
    shape = dict(box=(1.40, 1.0), rows=0.48, radius=0.40)                       # boxes just wide enough for their text
    states = (dict(ion=False, proton="E3922", spread=1.45, thr_drop=0.25, bond=False),
              dict(ion=True, proton="E3922", spread=1.16, hold=("E3922",), ion_shift=(0.75, 0.15), thr_drop=0.25),
              dict(ion=True, proton="E3848", spread=1.16, hold=("E3922",), ion_shift=(0.75, 0.15), thr_drop=0.25),
              dict(ion=True, proton="E3848", spread=1.16, hold=("E3848", "E3922", "T4931"), ion_shift=(0.0, 0.0), thr_drop=0.0))
    # each state drawn compactly; centres chosen so that the four states are separated by equal gaps (between the outer edges of their boxes)
    half = [(state["spread"] + shape["box"][0] / 2) * s for state in states]
    first, last = half[0] + 0.10, total - half[-1] - 0.10
    gap = (last - first - sum(half[1:-1]) * 2 - half[0] - half[-1]) / 3
    centers = [first]
    for index in range(1, 4):
        centers.append(centers[-1] + half[index - 1] + gap + half[index])
    TITLE_Y = 5.30
    titles = ("Closed,\nno Ca$^{2\\!+}$", "Ca$^{2\\!+}$ binds\nE3922", "Proton moves\nto E3848", "Open-site\ncoordination")
    notes = ("E3922 holds\nthe proton", "and directs\nthe proton\nto E3848", "along the\nhydrogen bond",
             "forces on Ca$^{2\\!+}$\nchange, which can\npromote opening")
    renderer = fig.canvas.get_renderer()
    per_pixel = total / ax.get_window_extent(renderer).width                     # data units per pixel (equal aspect)
    where = []
    for index, (cx, state) in enumerate(zip(centers, states)):
        where.append(site(ax, cx, cy, s, **state, **shape))
        title = ax.text(0, TITLE_Y, titles[index], fontsize=10.2, fontweight="bold", color=INK, ha="left", va="center", linespacing=1.0)
        block = 0.53 + title.get_window_extent(renderer).width * per_pixel        # number (0.23 to its centre, 0.30 to the text) and title
        start = cx - block / 2                                                    # number and title centred over the state
        title.set_x(start + 0.53)
        ax.text(start + 0.23, TITLE_Y, f"{index + 1}", fontsize=9.75, fontweight="bold", color="white", ha="center", va="center", zorder=5,
                bbox=dict(boxstyle="circle,pad=0.22", fc=INK, ec="none"))
        ax.text(cx, 1.05, notes[index], fontsize=9.0, color=INK, ha="center", va="top", linespacing=1.05)
    for index, label in enumerate((f"{CA}\nbinding", "proton\ntransfer", "force\nchange")):
        a, b = centers[index] + 0.95, centers[index + 1] - 0.6
        arrow(ax, (a, cy - 0.78), (b, cy - 0.78), color=INK, width=1.65, size=12)
        ax.text((a + b) / 2, cy - 0.62, label, fontsize=9.0, color=INK, ha="center", va="bottom", linespacing=1.05,
                fontweight="normal")
    left, right = where[2]["E3848"], where[2]["E3922"]
    hump_x = np.linspace(-0.48, 0.48, 80)
    middle = (left + right) / 2 + np.array((0.0, 0.42))
    hill = middle[1] + 0.58 * np.clip(1 - (hump_x / 0.46) ** 2, 0, None) ** 1.5  # a rounded mound, not a peak
    ax.fill_between(middle[0] + hump_x, middle[1], hill, color=PURPLE, alpha=0.22, lw=0, zorder=5)
    ax.plot(middle[0] + hump_x, hill, color=PURPLE, lw=1.5, zorder=6)
    arrow(ax, (middle[0] + 0.50, middle[1] + 0.20), (middle[0] - 0.50, middle[1] + 0.20), color=INK, width=1.8, size=8.25, zorder=7)
    ax.text(middle[0] + 0.58, middle[1] + 0.24, "tunneling", fontsize=9.0, color=INK, ha="left", va="center")
    proton, box_e3922 = where[0]["H"], where[0]["E3922"]
    oxygen = box_e3922 + np.array((0.62, 0.80))
    hydrogens = [oxygen + np.array(offset) for offset in ((-0.21, -0.13), (0.21, -0.13), (0.0, 0.25))]
    for hydrogen in hydrogens:
        ax.plot(*zip(oxygen, hydrogen), color=INK, lw=1.05, zorder=4)
        ax.add_patch(Circle(hydrogen, 0.105, fc="white", ec=INK, lw=0.9, zorder=5))
        ax.text(*hydrogen, "H", fontsize=6.0, color=INK, ha="center", va="center", zorder=6)
    ax.add_patch(Circle(oxygen, 0.15, fc=OXYGEN, ec=INK, lw=0.9, zorder=5))
    ax.text(*oxygen, "O", fontsize=6.9, color="white", fontweight="bold", ha="center", va="center", zorder=6)
    ax.text(oxygen[0] + 0.40, oxygen[1] + 0.02, "H$_3$O$^+$", fontsize=8.4, color=INK, ha="left", va="center")
    source = hydrogens[0] + np.array((-0.10, 0.03))                              # from the hydrogen on the side of E3922
    target = proton + np.array((0.0, 0.21))                                     # to the top of the proton circle
    bend = 0.45
    arrow(ax, source, target, color=INK, width=1.2, size=7.5, zorder=7, bend=bend)
    (x1, y1), (x2, y2) = source, target
    apex = ((x1 + x2) / 2 + 0.5 * bend * (y2 - y1), (y1 + y2) / 2 - 0.5 * bend * (x2 - x1))      # top of the arc (arc3 connection)
    ax.text(apex[0], apex[1] + 0.16, "H$^+$", fontsize=8.4, color=INK, ha="center", va="center", zorder=7)
    # force arrows on state 4: the transfer pulls Ca2+ and E3922 toward each other (direction found in all seven models)
    final_state = where[3]
    ion, anchor = final_state["Ca"], final_state["E3922"]
    toward = (anchor - ion) / np.linalg.norm(anchor - ion)
    aside = np.array((-toward[1], toward[0]))
    reach = np.linalg.norm(anchor - ion)
    for start, end in ((ion + 0.26 * reach * toward - 0.20 * aside, ion + 0.52 * reach * toward - 0.20 * aside),
                       (ion + 0.60 * reach * toward + 0.20 * aside, ion + 0.34 * reach * toward + 0.20 * aside)):
        arrow(ax, start, end, color=INK, width=2.1, size=9, zorder=7)
    ax.text(0.55, span + 0.20, "Proposed proton tunneling mechanism", fontsize=10.5, color=INK, ha="left", va="top", clip_on=False)   # title above step 1, level
    embolden(ax)                                                                                                             # with the panel letter; all text bold


# ------------------------------------------------------------------------------------------------ Figure 1
def distances(ax, rows):
    """Figure 1D: O...O distance of every structure of the survey (closed and open channels resolved at 3.5 A or better), grouped by channel
    state and ion: closed without ion, open with Ca2+, closed with Ca2+ (one structure, 26IW).  A group of five
    or more structures also has a box plot (median, quartiles, whiskers to the smallest and largest value)."""
    names = ["closed\nno ion", f"open\n{CA} bound", f"closed\n{CA} bound"]
    column = {0: 0, 4: 1, 2: 2}                          # groups of fig_survey_h.group: closed without ion, open with ion, closed with ion
    rng = np.random.default_rng(3)
    ax.axhline(3.2, **DIVIDER)                                                   # below 3.2 A: within reach of a hydrogen bond
    ax.text(-0.36, 3.26, "3.2 Å", fontsize=8.4, color=INK, ha="left", va="bottom")
    rows = [r for r in rows if "OO" in r]
    labelled = set(survey.SERIES) | {r["id"] for r in rows if "ion" in r and r["state"] == "closed"}      # B, C and the closed Ca2+-bound structure
    for g in range(3):
        values = [r["OO"] for r in rows if column[survey.group(r)] == g]
        if len(values) >= 5:
            line = dict(color=INK, lw=0.9)
            ax.boxplot([values], positions=[g], widths=0.56, whis=(0, 100), showfliers=False, manage_ticks=False, zorder=2, boxprops=line,
                       whiskerprops=line, capprops=line, medianprops=dict(color=INK, lw=1.9))
    for row in rows:
        x = column[survey.group(row)] + rng.uniform(-0.17, 0.17)
        series = row["id"] in labelled                       # labelled
        ax.plot(x, row["OO"], "s" if row["state"] == "closed" else "o", ms=4.4, mfc=INK, mec=INK, mew=1.05, zorder=4)   # one size; squares: closed
        if series:
            dx, dy = {"7UA3": (0.47, -0.30), "7UA4": (0.40, -0.36), "26IW": (0.34, -0.20)}.get(row["id"], (0.36, 0.48))
            ax.annotate(row["id"], (x, row["OO"]), (x + dx, row["OO"] + dy), fontsize=8.7, color=INK, ha="center", va="center",
                        arrowprops=dict(arrowstyle="-", lw=0.75, color=INK, shrinkA=0, shrinkB=2.5))
    counts = [sum(1 for r in rows if column[survey.group(r)] == g) for g in range(3)]
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{n}\n(n = {c})" for n, c in zip(names, counts)], fontsize=9.3, linespacing=1.05)
    ax.set_xlim(-0.45, 2.6); ax.set_ylim(2.3, 6.5)                          # room on the right for the label of 7UA4
    ax.set_ylabel("E3848–E3922 O···O distance (Å)")
    for state, symbol in (("open", "o"), ("closed", "s")):                    # the legend of panel E
        ax.plot([], [], symbol, ms=4, mfc=INK, mec=INK, ls="none", label=state)
    ax.legend(loc="upper right", ncol=2, columnspacing=1.0, handlelength=0.8, handletextpad=0.3, borderpad=0.1, borderaxespad=0.3)


def grip_boxes(ax, rows):
    """Figure 1E: distance from the ion to the nearest oxygen of E3848, E3922 and T4931 in the structures with an ion at the site.  One box plot
    per residue (median, quartiles, whiskers to the smallest and largest value), the structures as points in the colour of the residue."""
    marker = {"open": "o", "closed": "s"}
    rows = sorted((r for r in rows if "ion" in r and r["id"] not in V.FLAGGED), key=lambda r: r["A"][0])
    columns = (("E3848", TEAL, lambda r: r["A"][0]), ("E3922", ORANGE, lambda r: r["B"][0]), ("T4931", BLUE, lambda r: r["T"]))
    shift = np.random.default_rng(5).uniform(-0.17, 0.17, len(rows))
    line = dict(color=INK, lw=0.9)
    for x, (name, colour, value) in enumerate(columns):
        ax.boxplot([[value(r) for r in rows]], positions=[x], widths=0.56, whis=(0, 100), showfliers=False, manage_ticks=False, zorder=2, boxprops=line,
                   whiskerprops=line, capprops=line, medianprops=dict(color=INK, lw=1.9))
    for k, r in enumerate(rows):
        for x, (name, colour, value) in enumerate(columns):
            ax.plot(x + shift[k], value(r), marker[r["state"]], ms=4.4, mfc=colour, mec=colour, mew=1.05, zorder=4)
            if r["state"] == "closed":                           # the closed Ca2+-bound structure, labelled as in panel D
                ax.annotate(r["id"], (x + shift[k], value(r)), (x + shift[k] - 0.40, value(r) - 0.075), fontsize=8.7, color=INK, ha="center",
                            va="center", arrowprops=dict(arrowstyle="-", lw=0.75, color=INK, shrinkA=0, shrinkB=3.0))
    closed = [r["id"] for r in rows if r["state"] == "closed"]
    for state in ("open", "closed"):                                          # closed: the only closed structure is named
        ax.plot([], [], marker[state], ms=4, mfc=INK, mec=INK, ls="none", label=state if state == "open" else f"closed ({', '.join(closed)})")
    ax.legend(loc="upper left", ncol=2, columnspacing=1.0, handlelength=0.8, handletextpad=0.3, borderpad=0.1, borderaxespad=0.3)   # one line
    ax.set_xticks(range(3)); ax.set_xticklabels([f"{name}\n(n = {len(rows)})" for name, _, _ in columns], fontsize=9.3, linespacing=1.05)
    ax.set_xlim(-0.78, 2.5); ax.set_ylim(2.1, 3.42)                # room on the left for the label of 26IW, above for the legend
    ax.set_ylabel(f"Nearest oxygen to {CA} (Å)")


MAGENTA = "#C02BC9"
BOXINK = "#1C2E3D"                                                              # frame of the site in the overview


def embolden(ax):
    """Every text of a panel in bold: labels, tick labels, axis labels, legends, annotations."""
    from matplotlib.text import Text
    for text in ax.findobj(Text):
        text.set_fontweight("bold")


def site_close_up(fig, bounds, record, pdb, title, oo_offset=(0.0, -0.9)):
    """Figure 1B,C: the site of one structure (render_series_human.py), the O...O pair joined by a magenta dotted line with its length; the two
    panels share one crop, so the site is drawn at the same place and scale in each.  bounds: left, top, width (figure fractions).  Returns the axes."""
    s = record["structures"][pdb]
    unit = record["size"][1] / (2 * record["half_height_A"])
    every = np.array([v for name, item in record["structures"].items() if name in V.SERIES for v in item["px"].values()])
    low = np.floor(every.min(axis=0) - np.array((2.4, 2.2)) * unit).astype(int).clip(0)
    high = np.ceil(every.max(axis=0) + np.array((2.4, 1.2)) * unit).astype(int)
    image = plt.imread(BUILD / f"survey_{pdb}.png")[low[1]:high[1], low[0]:high[0]]
    height, width = image.shape[:2]
    x0, y_top, w = bounds
    figure_width, figure_height = fig.get_size_inches()
    h = w * figure_width / figure_height * height / width
    ax = fig.add_axes((x0, y_top - h, w, h))
    ax.imshow(image, zorder=2)
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")
    ax.plot([0, width, width, 0, 0], [0, 0, height, height, 0], color=PALE, lw=0.9, clip_on=False, zorder=9)
    px = {k: np.array(v) - low for k, v in s["px"].items()}
    for name, where in (("E3848", (0.12, 0.09)), ("E3922", (0.88, 0.09)), ("T4931", (0.62, 0.92))):
        ax.text(width * where[0], height * where[1], name, color=INK, fontsize=9.0, fontweight="bold", ha="center", va="center", zorder=10)
    a, b = (px[k] for k in s["pair_atoms"])
    ax.plot([a[0], b[0]], [a[1], b[1]], color=MAGENTA, lw=2.0, ls=(0, (1.2, 1.2)), zorder=8)
    middle = (a + b) / 2 + np.array(oo_offset) * unit
    ax.text(*middle, f"{s['distances_A']['pair']:.2f} Å", color=INK, fontsize=8.4, fontweight="bold", ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
    if s["has_ion"]:
        ax.text(*(px["Ca"] + np.array((1.6, 0.0)) * unit), CA, color=INK, fontsize=9.0, fontweight="bold", ha="left", va="center", zorder=10)
    else:
        ax.text(width * 0.83, height * 0.72, f"No {CA}", color=CALCIUM, fontsize=9.75, fontweight="bold", fontstyle="italic", ha="center", va="center",
                zorder=10)
    ax.annotate(title, (0.5, 1.0), xycoords="axes fraction", xytext=(0, 3), textcoords="offset points", fontsize=10.0, fontweight="bold", color=INK,
                ha="center", va="bottom")
    return ax


def site_schematic(ax, d, ion, note=None):
    """Figure 1B,C: the donor-acceptor geometry of one structure.  d: distances of the render record; ion: Ca2+ at the site.  Magenta dashed,
    O...O distances (nearest oxygens); grey lines, oxygen-Ca2+ distances (nearest oxygen of each residue)."""
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
    pos, (fw, fh) = ax.get_position(), ax.figure.get_size_inches()
    k = pos.height * fh / (pos.width * fw)                                       # x extent of a round shape of height 1 (axes fractions)
    bw, bh = 0.25, 0.22                                                           # box width and height (axes fractions)
    where = {"E3848": (0.11, 0.80), "E3922": (0.61, 0.80), "T4931": (0.35, 0.13)}
    style = {"E3848": (TEAL, TEAL_LIGHT, "O"), "E3922": (ORANGE, ORANGE_LIGHT, "O"), "T4931": (BLUE, BLUE_LIGHT, "C=O")}
    for name, (x, y) in where.items():
        colour, fill, group = style[name]
        ax.add_patch(FancyBboxPatch((x - bw / 2, y - bh / 2), bw, bh, boxstyle="round,pad=0,rounding_size=0.03", fc=fill, ec=colour, lw=1.5, zorder=4,
                                    clip_on=False))
        ax.text(x, y + 0.045, name, color=INK, fontsize=8.6, fontweight="bold", ha="center", va="center", zorder=5)
        ax.text(x, y - 0.050, group, color=INK, fontsize=8.6, ha="center", va="center", zorder=5)
    label = dict(color=INK, fontsize=8.4, ha="center", va="center", zorder=6, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
    (ax_, ay), (bx, by), (tx, ty) = where["E3848"], where["E3922"], where["T4931"]
    ax.plot([ax_ + bw / 2, bx - bw / 2], [ay, ay], color=PURPLE, lw=1.3, ls=(0, (2.2, 1.8)), zorder=2)     # E3848 ... E3922
    ax.text((ax_ + bx) / 2, ay + 0.075, f"{d['pair']:.2f} Å", **label)
    if not ion:
        cx, cy, r = 0.35, 0.48, 0.06                                                 # no ion: the crossed dashed circle of Figure 2A
        ax.add_patch(Ellipse((cx, cy), 2 * r * k, 2 * r, fc="white", ec=CALCIUM, lw=0.9, ls=(0, (2, 1.5)), zorder=3))
        ax.text(cx, cy, CA, color=CALCIUM, fontsize=6.6, ha="center", va="center", zorder=4, alpha=0.6)
        ax.plot([cx - r * k, cx + r * k], [cy - r, cy + r], color=CALCIUM, lw=1.1, zorder=5)
        ax.plot([cx - r * k, cx + r * k], [cy + r, cy - r], color=CALCIUM, lw=1.1, zorder=5)
        return
    cx, cy = 0.35, 0.46
    grip = dict(color=INK, lw=2.0, solid_capstyle="round", zorder=2)
    nearest = {"E3848": min(d["A_OE1"], d["A_OE2"]), "E3922": min(d["B_OE1"], d["B_OE2"]), "T4931": d["T_O"]}
    for name, end, offset in (("E3848", (ax_ + 0.06, ay - bh / 2), (0.095, 0.06)), ("E3922", (bx - 0.06, by - bh / 2), (0.125, -0.03)),
                              ("T4931", (tx, ty + bh / 2), (0.105, 0.0))):
        ax.plot([cx, end[0]], [cy, end[1]], **grip)
        mx, my = (cx + end[0]) / 2 + offset[0], (cy + end[1]) / 2 + offset[1]
        ax.text(mx, my, f"{nearest[name]:.2f} Å", **{k: v for k, v in label.items() if k != "bbox"})
    ax.add_patch(Ellipse((cx, cy), 0.15 * k, 0.15, fc=CALCIUM, ec=INK, lw=0.9, zorder=5))
    ax.text(cx, cy, CA, color="white", fontsize=6.6, fontweight="bold", ha="center", va="center", zorder=6)
    if note:
        ax.text(1.0, ay, note, color=INK, fontsize=9.0, fontweight="bold", ha="right", va="center", linespacing=1.1)


def overview_panel(fig, bounds, targets):
    """Figure 1A: the whole channel (render_overview_human.py) with the Ca2+ activation site of one protomer boxed, and an arrow from the box to
    each close-up (targets: their axes).  bounds: left, bottom, width, height of the space (figure fractions); the image fills it as far as its
    shape allows and is centred in it."""
    record = json.loads((BUILD / "overview_render_human.json").read_text(encoding="utf-8"))
    image = plt.imread(BUILD / f"overview_{record['pdb']}.png")
    height, width = image.shape[:2]
    x0, y0, w_max, h_max = bounds
    figure_width, figure_height = fig.get_size_inches()
    w = min(w_max, h_max * figure_height / figure_width * width / height)
    h = w * figure_width / figure_height * height / width
    ax = fig.add_axes((x0 + (w_max - w) / 2, y0 + (h_max - h) / 2, w, h))
    ax.imshow(image, zorder=2)
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")
    cx, cy = record["site_px"]
    half = 12.0 * record["px_per_A"]                                           # a box of 24 A around the ion of the site
    ax.add_patch(Rectangle((cx - half, cy - half), 2 * half, 2 * half, fc="none", ec=BOXINK, lw=1.8, zorder=6))
    ax.text(0.5, 1.0, "RyR2", transform=ax.transAxes, fontsize=10.5, fontweight="bold", color=INK, ha="center", va="bottom", clip_on=False)
    ax.annotate(f"{CA} activation\nsite", (cx - half, cy - half), xytext=(0.012, 1 - 0.78 / fig.get_size_inches()[1]), textcoords="figure fraction", fontsize=9.0,
                fontweight="bold", color=INK, ha="left", va="top", linespacing=1.05, zorder=8,
                arrowprops=dict(arrowstyle="-|>", mutation_scale=9, lw=1.2, color=INK, ls=(0, (1.5, 1.5)), shrinkA=2, shrinkB=1))   # dotted arrow to the box
    for target, corner in zip(targets, ((cx + half, cy - half), (cx + half, cy + half))):
        fig.add_artist(ConnectionPatch(corner, (-0.02, 0.5), coordsA=ax.transData, coordsB=target.transAxes, arrowstyle="-|>", mutation_scale=13,
                                       lw=1.8, color=INK, shrinkA=0, shrinkB=0, zorder=20))
    return ax


def figure1():
    record = json.loads((BUILD / "survey_render_human.json").read_text(encoding="utf-8"))      # human series (render_series_human.py)
    rows = V.survey_rows()
    survey.BAD = set(V.FLAGGED)
    survey.SERIES = {"7UA3": "closed", "7UA4": "open"}
    height = 9.6
    fig = plt.figure(figsize=(7.2, height), dpi=600, facecolor="white")
    top = lambda inches: 1 - inches / height                                   # noqa: E731  (position given in inches from the top)
    titles = {"7UA3": "Closed human RyR2 (7UA3)", "7UA4": "Open human RyR2 (7UA4)"}
    rows_top = {"7UA3": 0.30, "7UA4": 2.02}
    close = {pdb: site_close_up(fig, (0.40, top(rows_top[pdb]), 0.28), record, pdb, titles[pdb]) for pdb in V.SERIES}
    schematics = []
    for pdb, axis_ in close.items():
        box = axis_.get_position()
        s = record["structures"][pdb]
        schematic = fig.add_axes((0.70, box.y0, 0.30, box.height))
        site_schematic(schematic, s["distances_A"], s["has_ion"])
        embolden(schematic); embolden(axis_)
        schematics.append(schematic)
    low, high = close["7UA4"].get_position().y0, top(0.34)                      # room above for the label "RyR2"
    overview_panel(fig, (0.03, low, 0.30, high - low), [close["7UA3"], close["7UA4"]])   # A: where the site lies in the channel
    panel_d = fig.add_axes((0.085, top(6.0), 0.42, 2.10 / height))
    distances(panel_d, rows)
    panel_e = fig.add_axes((0.64, top(6.0), 0.345, 2.10 / height))
    grip_boxes(panel_e, rows)
    embolden(panel_d); embolden(panel_e)
    # the drawn content of the two schematics ends where panel E ends (its right spine); the space gained goes between close-up and schematic
    renderer = fig.canvas.get_renderer()
    inverse = fig.transFigure.inverted()
    right = max(inverse.transform(artist.get_window_extent(renderer))[1][0]                # drawn content only (the empty axes area is wider)
                for a in schematics for artist in [*a.texts, *a.patches, *a.lines])
    shift = panel_e.get_position().x1 - right - 0.02
    for a in schematics:
        b = a.get_position()
        a.set_position((b.x0 + shift, b.y0, b.width, b.height))
    mechanism(fig, (0.01, top(9.58), 0.98, 2.62 / height))
    for x, y, letter in ((0.008, top(0.04), "a"), (0.372, top(0.04), "b"), (0.372, top(1.76), "c"), (0.008, top(3.62), "d"), (0.555, top(3.62), "e"),
                         (0.008, top(6.62), "f")):                         # F above the title of panel F
        panel_label(fig, x, y, letter)
    save(fig, "Figure1")


# ------------------------------------------------------------------------------------------------ Figure 2
MODEL_PANEL_HEIGHT = 3.45                                                       # height of the strip of Figure 2A (inches)


def model_panel(fig, y0):
    """Figure 2A: how the model of the site is set up and what is computed with it, in the style of Figure 1F, without
    numbers and without a panel title.  At the left the two kinds of structure from which the models are built, the
    renders of Figure 1B and 1C (narrower; their O...O distances are given there): without Ca2+ above, with Ca2+ bound below.  In the
    middle the model: the atoms treated by quantum mechanics inside a dashed line, the protein around them as point charges (a ring of
    signs), a dashed proton at each glutamate, and the ion as a dashed, unfilled circle, since it is at the site or not.  At the right the
    three calculations, each in a box of its own, with the proton on E3922 (left), an arrow dE and the proton on E3848 (right): the site
    without Ca2+ (panel B), the Ca2+-bound site (panel C, with) and the same site without the ion (panel C, without).  y0: lower edge of
    the strip (inches); it spans the figure width and is MODEL_PANEL_HEIGHT tall."""
    width, figure_height = fig.get_size_inches()
    ax = inch_axes(fig, 0, y0, width, MODEL_PANEL_HEIGHT)
    s = SITE_1F_UNIT
    middle = 1.90                                                                # centre of the structures and of the model (inches)
    render_w, ring, gap = 1.25, 0.15, 0.46
    model_half = (1.36 + 0.70) * s + 0.10                                        # half width of the dashed line of the model
    edge = 0.08 + render_w                                                       # right edge of the two structures
    x0 = 0.08 + render_w / 2
    x1 = edge + gap + ring + model_half
    case = (x1 + model_half + ring + 0.48, width - 0.05)                         # left and right edge of the boxes of the three calculations
    pad = 0.07                                                                   # between a box and what it holds
    apart, bound = 1.45, 1.20                                                    # spread of the glutamates without Ca2+ and with Ca2+ bound
    x_left, x_right = case[0] + pad + (apart + 0.70) * s, case[1] - pad - (apart + 0.70) * s   # centres of the two states of a calculation

    # the two structures: without Ca2+ above, with Ca2+ bound below, joined by a bracket from which the arrow to the model starts
    record = json.loads((BUILD / "survey_render_human.json").read_text(encoding="utf-8"))
    between, centres = 0.36, []                                                  # room between the two frames for the title of the lower one
    for pdb, title, above in (("7UA3", f"No {CA} (7UA3)", True), ("7UA4", f"{CA} bound (7UA4)", False)):
        render = site_close_up(fig, (0.08 / width, 0.5, render_w / width), record, pdb, "")
        box = render.get_position()
        tall = box.height * figure_height
        low = middle + between / 2 if above else middle - between / 2 - tall     # lower edge of the frame (inches in the strip)
        render.set_position((box.x0, (y0 + low) / figure_height, box.width, box.height))
        for text in render.texts:                                                # the frame is narrower than in Figure 1
            if text.get_text() in ("E3848", "E3922"):
                text.set_x(render.get_xlim()[1] * (0.20 if text.get_text() == "E3848" else 0.80))
            elif "Å" in text.get_text() or text.get_text().startswith("No "):    # the distance is in Figure 1, the ion is named in the title
                text.set_visible(False)
        embolden(render)
        ax.text(x0, low + tall + 0.04, title, fontsize=8.7, color=INK, ha="center", va="bottom")
        centres.append(low + tall / 2)
    ax.text(x0, low - 0.08, "atoms where the\nstructures place them", fontsize=8.7, color=INK, ha="center", va="top", linespacing=1.05)
    ax.plot([edge + 0.03, edge + 0.10, edge + 0.10, edge + 0.03], [centres[0], centres[0], centres[1], centres[1]], color=INK, lw=1.65,
            solid_joinstyle="miter", solid_capstyle="butt", zorder=3)

    # the model: the ion is there or not
    cy = middle + 0.575 * s                                                      # the drawing of the site is centred on middle
    site(ax, x1, cy, s, ion="optional", proton="both", spread=1.36, ion_shift=(0.75, 0.15), thr_drop=0.25, **SITE_1F)
    top, bottom = cy + 1.45 * s + 0.10, cy - 2.60 * s - 0.10
    ax.add_patch(FancyBboxPatch((x1 - model_half, bottom), 2 * model_half, top - bottom, boxstyle="round,pad=0,rounding_size=0.12", fc="none", ec=INK,
                                lw=1.2, ls=(0, (3.2, 2.2)), zorder=2))
    rng = np.random.default_rng(7)
    left, right, low, high = x1 - model_half - ring, x1 + model_half + ring, bottom - ring, top + ring
    corners = np.array(((left, low), (right, low), (right, high), (left, high), (left, low)))
    lengths = np.linalg.norm(np.diff(corners, axis=0), axis=1)
    count = int(round(lengths.sum() / 0.25))
    for index, along in enumerate((np.arange(count) + 0.5) * lengths.sum() / count):   # the signs, evenly spaced along the rectangle
        side = int(np.searchsorted(np.cumsum(lengths), along))
        x, y = corners[side] + (along - np.cumsum(lengths)[side] + lengths[side]) / lengths[side] * (corners[side + 1] - corners[side])
        dx, dy = rng.uniform(-0.04, 0.04, 2)
        if side in (1, 3) and middle - 0.14 < y < middle + 0.30:                 # room for the arrows to and from the model
            continue
        ax.text(x + dx, y + dy, "+" if (index * 7) % 3 else "−", fontsize=8.4, color=INK, ha="center", va="center", zorder=2)
    ax.text(x1, high + 0.12, "Model of the site", fontsize=10.2, fontweight="bold", color=INK, ha="center", va="bottom")
    ax.text(x1, low - 0.14, "dashed line, quantum mechanics\n+ and −, the protein around it\nas point charges", fontsize=8.7, color=INK, ha="center",
            va="top", linespacing=1.05)

    # the three calculations, each in a box: the proton on E3922 (left), dE, the proton on E3848 (right)
    cases = ((f"No {CA} (panel B)", dict(ion=False, spread=apart, bond=False)),
             (f"{CA} bound (panel C, with)", dict(ion=True, spread=bound, hold=("E3922",), ion_shift=(0.75, 0.15))),
             (f"Same site without {CA} (panel C, without)", dict(ion="deleted", spread=bound, ion_shift=(0.75, 0.15))))
    upper, ticks = MODEL_PANEL_HEIGHT - 0.08, []                                 # upper edge of the next box
    for label, state in cases:
        y = upper - 0.48                                                         # centre of the glutamate boxes of the two states
        lower = y - (0.15 if state["ion"] is False else 0.475) - pad             # below the boxes, or below the ion
        ax.add_patch(FancyBboxPatch((case[0], lower), case[1] - case[0], upper - lower, boxstyle="round,pad=0,rounding_size=0.06", fc="none", ec=INK,
                                    lw=0.9, zorder=1))
        ax.text(sum(case) / 2, upper - 0.14, label, fontsize=8.7, color=INK, ha="center", va="center")
        site(ax, x_left, y - 0.95 * s, s, proton="E3922", threonine=False, **state, **SITE_1F)
        site(ax, x_right, y - 0.95 * s, s, proton="E3848", threonine=False, **state, **SITE_1F)
        half = (state["spread"] + 0.70) * s
        arrow(ax, (x_left + half + 0.08, y), (x_right - half - 0.08, y), color=INK, width=1.65, size=12)
        ax.text((x_left + x_right) / 2, y + 0.06, "ΔE", fontsize=10.5, color=INK, ha="center", va="bottom")
        ticks.append((upper + lower) / 2)
        upper = lower - 0.08
    ax.text(sum(case) / 2, upper + 0.02, "ΔE = E(H on E3848) − E(H on E3922)\nnegative, the proton prefers E3848", fontsize=8.7, color=INK,
            ha="center", va="top", linespacing=1.05)

    # arrows from the structures to the model and from the model to a bracket that joins the three boxes
    a, b = edge, x1 - model_half - ring
    arrow(ax, (a + 0.10, middle), (b - 0.10, middle), color=INK, width=1.65, size=12)
    ax.text((a + b) / 2 + 0.12, middle + 0.09, "cut out", fontsize=8.4, color=INK, ha="center", va="bottom")           # clear of the bracket
    a, b = x1 + model_half + ring, case[0] - 0.10
    for y in ticks:
        ax.plot([b, b + 0.07], [y, y], color=INK, lw=1.65, solid_capstyle="butt", zorder=3)
    ax.plot([b, b], [ticks[0] + 0.011, ticks[-1] - 0.011], color=INK, lw=1.65, solid_capstyle="butt", zorder=3)
    arrow(ax, (a + 0.10, middle), (b - 0.02, middle), color=INK, width=1.65, size=12)
    embolden(ax)
    return ax


def preference_axes(ax, low, high, lines=2):
    ax.axhline(0, **DIVIDER)
    ax.set_ylim(low, high)
    ax.set_ylabel(f"ΔE = E(H on E3848) − E(H on E3922)\n({KCAL})" if lines == 2 else f"ΔE = E(H on E3848)\n− E(H on E3922)\n({KCAL})")


def bar(ax, x, value, status, width=0.62, label=True, offset=0.7):
    assert status == "real"
    ax.bar(x, value, width, zorder=3, fc=PURPLE, ec=PURPLE, lw=1.2, alpha=1.0)
    if label:
        ax.text(x, value + (offset if value > 0 else -offset), minus(value), fontsize=9.75, color=INK, ha="center",
                va="bottom" if value > 0 else "top", fontweight="bold")


def series_panel(ax):
    """Figure 2B: which glutamate holds the proton in the closed sites without Ca2+,
    one bar for each model."""
    free, _, status = V.free()
    assert status == "real" and [r["id"] for r in free] == list(V.CLOSED_FREE)
    for x, r in enumerate(free):
        bar(ax, x, r["dE"], status)
    ax.set_ylim(0, 68)
    ax.set_ylabel(f"ΔE = E(H on E3848) − E(H on E3922)\n({KCAL})")
    ax.set_xticks(range(len(free))); ax.set_xticklabels([f"{r['id']}\nhuman\nclosed" for r in free], fontsize=8.7, linespacing=1.2)
    ax.set_xlim(-0.6, len(free) - 0.4)
    ax.text(0.5, 0.975, f"no {CA}", transform=ax.transAxes, fontsize=9.75, color=INK, ha="center", va="top")
    ax.text(0.5, 0.895, "proton on E3922 preferred", transform=ax.transAxes, fontsize=9.45, color=INK, fontweight="bold", ha="center", va="top")


def removal_panel(ax):
    """Figure 2C: the Ca2+-bound models with the ion and with the ion deleted,
    every other atom in place."""
    preference_axes(ax, -36, 14)
    ticks, models = [], [pdb for pdb in ("7UA4", "26IW", "26IT") if V.value("dE_no_Ca", pdb)[1] == "real"]
    for index, pdb in enumerate(models):
        x = 2.1 * index
        bar(ax, x, *V.value("dE_fixed", pdb), offset=0.6); bar(ax, x + 0.8, *V.value("dE_no_Ca", pdb), offset=0.6)
        ticks += [x, x + 0.8]
        ax.text(x + 0.4, -0.105, f"{pdb}\n{V.FORCE_SPECIES[pdb]}\n{V.FORCE_STATE[pdb]}", transform=ax.get_xaxis_transform(), fontsize=8.7, ha="center", va="top",
                linespacing=1.2)
    ax.set_xticks(ticks); ax.set_xticklabels(["with", "without"] * len(models), fontsize=8.4)
    ax.set_xlim(-0.6, 2.1 * len(models) - 0.7)
    ax.text(0.5, -0.30, f"{CA} in the model", transform=ax.transAxes, fontsize=9.3, ha="center", va="top")
    ax.text(0.98, 0.025, "proton on E3848 preferred", transform=ax.transAxes, fontsize=9.45, color=INK, fontweight="bold", va="bottom", ha="right")


def figure2():
    """Figure 2: A, the model of the site and the three calculations (model_panel); B, closed sites without Ca2+ (series_panel); C, Ca2+-bound
    models with the ion and with the ion deleted (removal_panel)."""
    plots = 3.75                                                             # height of the part with the two plots (inches)
    height = plots + MODEL_PANEL_HEIGHT
    fig = plt.figure(figsize=(7.2, height), dpi=600, facecolor="white")
    panel_b = fig.add_axes((0.115, 0.95 / height, 0.375, 2.5 / height))
    series_panel(panel_b)
    panel_c = fig.add_axes((0.62, 0.95 / height, 0.365, 2.5 / height))
    removal_panel(panel_c)
    embolden(panel_b); embolden(panel_c)                                     # all text bold, as in Figure 1
    model_panel(fig, plots)
    for x, y, letter in ((0.008, 1 - 0.04 / height, "a"), (0.008, 3.86 / height, "b"), (0.522, 3.86 / height, "c")):
        panel_label(fig, x, y, letter)
    save(fig, "Figure2")


RELAXED_DISTANCES = V.RELAXED_DISTANCES["7U9Z"]           # O...O distances with both relaxed states, 7U9Z (2.60-3.00 A)
RELAXED_DISTANCES_7UA4 = V.RELAXED_DISTANCES["7UA4"]      # the same for 7UA4 (2.50-3.00 A)
HARDING = V.HARDING                                       # Ca2+-oxygen distances of high-resolution structures (Harding 2006), mean and SD


def harding_lines(ax, name, x=None):
    """The Harding 2006 distance for one ligand: dashed at the mean, dotted at +- one SD; across the plot, or over the span x = (x0, x1)."""
    mean, sd = HARDING[name]
    for y, lw, ls in ((mean, 0.9, (0, (5, 3))), (mean - sd, 0.6, (0, (1, 2))), (mean + sd, 0.6, (0, (1, 2)))):
        if x is None:
            ax.axhline(y, color=INK, lw=lw, ls=ls, zorder=1)
        else:
            ax.plot(x, (y, y), color=INK, lw=lw, ls=ls, zorder=1)


def reference_panel(axes):
    """Figure 4D: for E3848, E3922 and T4931, one plot each, left to right: the relaxed 7UA4 and 7U9Z sites with the proton on E3922 (open
    circle) and on E3848 (crossed), means over the relaxed O...O distances (values.RELAXED_DISTANCES), against the Ca2+-oxygen distances
    of high-resolution protein structures (Harding 2006: dashed mean, dotted +- SD)."""
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    models = (("7UA4", V.relaxed_shift("7UA4", distances=RELAXED_DISTANCES_7UA4)), ("7U9Z", V.relaxed_shift("7U9Z", distances=RELAXED_DISTANCES)))
    assert all(own is not None for _, own in models), "a relaxed state is missing or not converged"
    for ax, name in zip(axes, ("E3848", "E3922", "T4931")):
        harding_lines(ax, name)
        for x, (pdb, own) in enumerate(models):
            before = float(np.mean([own[R]["before"][name] for R in own]))
            after = float(np.mean([own[R]["after"][name] for R in own]))
            ax.annotate("", (x, after), (x, before), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.1, mutation_scale=8, shrinkA=4.6,
                        shrinkB=4.6), zorder=4)
            ax.plot(x, before, "o", ms=5.8, mfc="white", mec=PURPLE, mew=1.3, zorder=5)
            ax.plot(x, after, "o", ms=5.8, mfc="white", mec=PURPLE, mew=1.3, zorder=5)
            ax.plot(x, after, "x", ms=3.8, mec=PURPLE, mew=1.2, zorder=6)
        ax.text(0.02, 0.95, name, transform=ax.transAxes, fontsize=7.2, color=INK, ha="left", va="top")
        ax.set_xlim(-0.6, 1.6); ax.set_xticks(range(2)); ax.set_xticklabels([pdb for pdb, _ in models])
        ax.set_ylim(2.12, 2.62); ax.set_yticks((2.2, 2.4, 2.6))                    # one close range, so the shifts can be seen
        ax.tick_params(labelsize=7.4)
        ax.set_xlabel("Relaxed site", fontsize=8.6)
    axes[0].set_ylabel(f"Nearest oxygen to {CA} (Å)", fontsize=8.6)
    handles = [Line2D([], [], marker="o", ls="none", ms=5.6, mfc="white", mec=PURPLE, mew=1.3),
               (Line2D([], [], marker="o", ls="none", ms=5.6, mfc="white", mec=PURPLE, mew=1.3),
                Line2D([], [], marker="x", ls="none", ms=3.7, mec=PURPLE, mew=1.2)),
               Line2D([], [], color=INK, lw=0.9, ls=(0, (5, 3)))]
    axes[1].legend(handles=handles, labels=["proton on E3922", "proton on E3848", "Harding 2006, mean ± SD"],
                   handler_map={tuple: HandlerTuple(ndivide=1)}, fontsize=7.0, frameon=False, handletextpad=0.3, columnspacing=1.0,
                   loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, borderaxespad=0.2)


AFTER_R = 2.70                                                                  # O...O of the relaxed pair drawn in Figure 4B (A)


def after_force_panel(ax, pdb="7UA4", r=AFTER_R, fs=8.4):
    """Figure 4B: the site as it settles after the proton has moved, from the two relaxed geometries of run_closing.py at one
    fixed O...O (r): proton on E3922 (grey, before) and on E3848 (colour, after), at true scale, both drawn with Ca2+ at the same place so
    that what moves is each ligand relative to the ion.  Seen along the direction (2-degree grid) in which the drawn Ca2+-oxygen distances and
    their changes come closest to the true ones (within 0.07 A for 7UA4 at 2.70 A).  Arrows: the oxygen of each glutamate that binds Ca2+,
    from before to after.  The three distances printed are the means over the relaxed O...O distances (relaxed_shift), the same numbers as Figure 4D;
    those at r differ from them by at most 0.01 A.  The water molecules on Ca2+ are not drawn."""
    before, after = V.relaxed_geometry(pdb, "E3922", r), V.relaxed_geometry(pdb, "E3848", r)

    def nearest(geometry, residue):
        return min((f"{residue} OE1", f"{residue} OE2"), key=lambda k: np.linalg.norm(geometry[k] - geometry["5003 CA"]))

    pairs = [(nearest(before, res), nearest(after, res)) for res in (3848, 3922)] + [("4931 O", "4931 O")]
    best = None
    for th in np.linspace(0, np.pi, 91):
        for ph in np.linspace(0, np.pi, 91):
            n = np.array((np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)))
            err = 0.0
            for kb, ka in pairs:
                u, w = before[kb] - before["5003 CA"], after[ka] - after["5003 CA"]
                d3b, d3a = np.linalg.norm(u), np.linalg.norm(w)
                d2b, d2a = np.linalg.norm(u - (u @ n) * n), np.linalg.norm(w - (w @ n) * n)
                err += ((d2a - d2b) - (d3a - d3b)) ** 2 + 0.2 * ((d3b - d2b) ** 2 + (d3a - d2a) ** 2)
            if best is None or err < best[0]:
                best = (err, n)
    n = best[1]
    ca = before["5003 CA"]
    o48, o22 = before[nearest(before, 3848)], before[nearest(before, 3922)]
    x = (o22 - o48) - ((o22 - o48) @ n) * n                                      # E3848 to the left, E3922 to the right
    x /= np.linalg.norm(x)
    y = np.cross(n, x)
    if ((o48 + o22) / 2 - ca) @ y < 0:                                           # the glutamates above Ca2+
        y = -y

    def flat(geometry, key):                                                     # in the plane of view, Ca2+ of the same state at the origin
        p = geometry[key] - geometry["5003 CA"]
        return np.array((p @ x, p @ y))

    residues = (("3848", TEAL, (("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2"))),
                ("3922", ORANGE, (("CB", "CG"), ("CG", "CD"), ("CD", "OE1"), ("CD", "OE2"))),
                ("4931", BLUE, (("CA", "C"), ("C", "O"), ("C", "4932 N"))))
    pale = "#BDBDBD"
    for geometry, state in ((before, "before"), (after, "after")):
        now = state == "after"
        z = 5 if now else 2
        for res, colour, bonds in residues:
            c = colour if now else pale
            for a, b in bonds:
                p = flat(geometry, f"{res} {a}")
                q = flat(geometry, b if " " in b else f"{res} {b}")
                ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=2.4 if now else 1.6, solid_capstyle="round", zorder=z)
            for name in (("O",) if res == "4931" else ("OE1", "OE2")):
                ax.add_patch(Circle(flat(geometry, f"{res} {name}"), 0.17, fc=c if now else "white", ec=c, lw=1.0, zorder=z + 1))
        h = flat(geometry, "3848 HTRANS")
        donor = min(("3922 OE1", "3922 OE2", "3848 OE1", "3848 OE2"), key=lambda k: np.linalg.norm(geometry[k] - geometry["3848 HTRANS"]))
        d = flat(geometry, donor)
        ax.plot([d[0], h[0]], [d[1], h[1]], color=PURPLE if now else pale, lw=1.3, zorder=z)
        ax.add_patch(Circle(h, 0.11, fc=PURPLE if now else "white", ec=PURPLE if now else pale, lw=1.0, zorder=z + 1))
    ax.add_patch(Circle((0, 0), 0.32, fc=CALCIUM, ec=CALCIUM, lw=1.0, zorder=7))
    ax.text(0, 0, CA, fontsize=fs * 0.72, color="white", ha="center", va="center", fontweight="bold", zorder=8)

    # the three distances, before -> after (means over the relaxed O...O distances, as Figure 4D)
    shift = V.relaxed_shift(pdb, distances=RELAXED_DISTANCES_7UA4)
    mean = {k: (np.mean([shift[R]["before"][k] for R in shift]), np.mean([shift[R]["after"][k] for R in shift])) for k in ("E3848", "E3922", "T4931")}
    where = {}
    for name, key, colour in (("E3848", nearest(after, 3848), TEAL), ("E3922", nearest(after, 3922), ORANGE), ("T4931", "4931 O", BLUE)):
        q = flat(after, key)
        ax.plot([0, q[0]], [0, q[1]], color=GREY, lw=0.9, ls=(0, (2, 1.5)), zorder=3)
        where[name] = q
    # no arrows from before to after: at 0.2-0.4 A their heads cover the atoms; the grey and coloured positions show the move
    label = dict(fontsize=fs, fontweight="bold", va="center", zorder=10)
    for name, colour, offset, ha in (("E3848", TEAL, (-0.30, -0.10), "right"), ("E3922", ORANGE, (0.30, -0.10), "left"),
                                     ("T4931", BLUE, (0.25, -0.30), "left")):
        m = where[name] / 2 + np.array(offset)
        b0, a0 = mean[name]
        ax.text(*m, f"{b0:.2f} → {a0:.2f} Å", color=INK, ha=ha, **label)
    for name, key, colour, offset, ha in (("E3848", "3848 CG", TEAL, (-0.45, 0.0), "right"), ("E3922", "3922 CB", ORANGE, (0.0, 0.45), "center"),
                                          ("T4931", "4931 CA", BLUE, (-0.15, 0.45), "center")):
        ax.text(*(flat(after, key) + np.array(offset)), name, color=INK, ha=ha, **label)
    h = flat(after, "3848 HTRANS")
    ax.text(h[0] + 0.12, h[1] + 0.42, "H$^{+}$", color=INK, ha="left", **label)
    return where
def figure4():
    """Force change when the proton moves from E3922 to E3848, at the deposited geometry of one model per Ca2+-bound data set."""
    forces = {pdb: V.force_change(pdb) for pdb in V.FORCE_ALL}
    forces = {pdb: f for pdb, f in forces.items() if f}
    main = forces["7UA4"]
    height = 3.55
    fig = plt.figure(figsize=(7.2, height), dpi=600, facecolor="white")
    shift = 0.10
    top = lambda inches: 1 - (inches + shift) / height           # noqa: E731  (position given in inches from the top of the earlier rows)

    ax = blank(fig, (0.0, top(3.3), 0.355, 3.1 / height), xlim=(-3.75, 3.15), ylim=(-4.15, 3.0), equal=True)
    where = site(ax, 0.0, 0.25, 1.15, ion=True, proton="E3848", spread=1.7, hold=("E3922",), ion_shift=(0.75, 0.1), thr_drop=0.15, fontsize=8.6)
    ghost = where["E3922"] - (where["H"] - where["E3848"])                            # where the proton was, on E3922
    ax.add_patch(Circle(ghost, 0.19 * 1.15, fc="white", ec=INK, lw=1.05, ls=(0, (1.5, 1.2)), zorder=5))
    arrow(ax, ghost + (-0.25, 0.22), where["H"] + (0.25, 0.22), bend=0.35, width=1.2, size=7.5, zorder=8)
    calcium, right, left, bottom = where["Ca"], where["E3922"], where["E3848"], where["T4931"]

    def along(a, b):
        return (b - a) / np.linalg.norm(b - a)

    def beside(v):
        return np.array((-v[1], v[0]))

    to_right, to_left = along(calcium, right), along(calcium, left)
    length = lambda value: 0.62                                                        # noqa: E731  (not to scale; the numbers give the sizes)
    thin = dict(color=INK, width=1.7, size=9.0, zorder=9)
    number = dict(fontsize=8.6, fontweight="bold", color=INK, ha="center", va="center", zorder=10)
    toward = main["dF"]["Ca"] * main["toward"]["E3922 O"]
    half = np.array((1.55, 0.90)) * 1.15 / 2                                          # half width and height of the boxes (site(), s = 1.15)
    radius = 0.36 * 1.15

    def leaving(centre, direction, offset=np.zeros(2)):                                # where a ray from centre + offset leaves the box
        p = centre + offset
        return p + direction * min((centre[k] + np.sign(direction[k]) * half[k] - p[k]) / direction[k] for k in (0, 1) if abs(direction[k]) > 1e-9)

    # Ca2+, toward E3922, on one side of the line that joins them; E3922, toward Ca2+, on the other side (the pair pulled together)
    side = 0.20
    start = calcium - side * beside(to_right) + np.sqrt(radius ** 2 - side ** 2) * to_right
    arrow(ax, start, start + length(toward) * to_right, **thin)
    ax.text(*(start + 0.40 * to_right - 0.34 * beside(to_right)), f"{toward:.1f}", **{**number, "ha": "left"})
    start = leaving(right, -to_right, side * beside(to_right))
    arrow(ax, start, start - length(main["pull"]["E3922"]) * to_right, **thin)
    ax.text(*(start - 0.36 * to_right + 0.30 * beside(to_right)), f"{main['pull']['E3922']:.1f}", **{**number, "ha": "right"})
    # E3848, pushed away from Ca2+: from the far edge of its box, outward along the line from Ca2+
    start = leaving(left, to_left)
    arrow(ax, start, start + length(main["pull"]["E3848"]) * to_left, **thin)
    ax.text(*(start + 0.36 * to_left + 0.34 * beside(to_left)), f"{abs(main['pull']['E3848']):.1f}", **number)
    to_bottom = along(calcium, bottom)
    carbonyl = main["carbonyl"]
    start = leaving(bottom, to_bottom) if carbonyl < 0 else leaving(bottom, -to_bottom)
    arrow(ax, start, start + (1 if carbonyl < 0 else -1) * length(carbonyl) * to_bottom, **thin)
    value = ax.text(*(start + 0.34 * to_bottom + 0.30 * beside(to_bottom)), f"{abs(carbonyl):.1f}", **{**number, "ha": "left"})
    ax.apply_aspect()                                                                  # the unit, once, after 3.4 on the same line
    end = ax.transData.inverted().transform(value.get_window_extent(fig.canvas.get_renderer()))[1][0]
    ax.text(end + 0.12, value.get_position()[1], FORCE, fontsize=7.8, color=INK, ha="left", va="center", zorder=10)
    ax.text(-0.2, -3.75, "open human model (7UA4)\nno other atom moves", fontsize=7.8, color=INK, ha="center", va="center", linespacing=1.05)


    ax = blank(fig, (0.355, top(3.3), 0.31, 3.1 / height), xlim=(-4.8, 4.4), ylim=(-3.3, 8.0), equal=True)    # C: the site after the force
    after_force_panel(ax, fs=7.2)
    from matplotlib.lines import Line2D
    from matplotlib.legend_handler import HandlerTuple
    ax.legend(handles=[Line2D([], [], color="#BDBDBD", lw=1.6, solid_capstyle="round"),
                       tuple(Line2D([], [], color=c, lw=2.4, solid_capstyle="round") for c in (TEAL, ORANGE, BLUE))],
              labels=["proton on E3922", "proton on E3848"], handler_map={tuple: HandlerTuple(ndivide=None, pad=0.25)}, loc="center",
              bbox_to_anchor=(-0.2, 6.9), bbox_transform=ax.transData, fontsize=7.4, frameon=False, handlelength=3.0, handletextpad=0.5,
              labelspacing=0.3, borderaxespad=0.0)

    ax = fig.add_axes((0.755, top(2.70), 0.235, 2.35 / height))                       # D: the force change in the nine models
    rank = {("human", "open"): 0, ("mouse", "open"): 1, ("mouse", "closed"): 2}       # human open, mouse open, then the closed Ca2+-bound one
    order = sorted(forces, key=lambda p: (rank.get((forces[p]["species"], forces[p]["state"]), 3), V.FORCE_ALL.index(p)))
    from matplotlib.colors import to_rgba
    from matplotlib.lines import Line2D
    quantities = (("E3848", TEAL, lambda f: f["pull"]["E3848"]), ("E3922", ORANGE, lambda f: f["pull"]["E3922"]),
                  (CA, CALCIUM, lambda f: f["dF"]["Ca"] * f["toward"]["E3922 O"]))
    ax.axhline(0, **DIVIDER)                                                          # above: pulled together; below: pushed apart
    spread = np.linspace(0.17, -0.17, len(order))                                     # the models side by side, 7UA4 on the right
    line = dict(color=INK, lw=0.9)
    k = order.index("7UA4")
    for x, (_, colour, value) in enumerate(quantities):
        y = np.array([value(forces[p]) for p in order])
        ax.boxplot([y], positions=[x], widths=0.56, whis=(0, 100), showfliers=False, manage_ticks=False, zorder=2, boxprops=line,
                   whiskerprops=line, capprops=line, medianprops=dict(color=INK, lw=1.9))
        ax.plot(x + spread, y, "o", ms=3.8, mfc=colour, mec=colour, zorder=4)
        ax.annotate("7UA4", (x + spread[k], y[k]), (x + spread[k] + 0.33, y[k] + 13), fontsize=7.2, color=INK,
                    ha="center", va="center", arrowprops=dict(arrowstyle="-", lw=0.75, color=INK, shrinkA=0, shrinkB=2.5), zorder=6)
    ax.set_xticks(range(len(quantities))); ax.set_xticklabels([f"{q[0]}\n(n = {len(order)})" for q in quantities], fontsize=8.0, linespacing=1.05)
    ax.set_xlim(-0.5, len(quantities) - 0.22); ax.set_ylim(-80, 115)
    ax.set_ylabel(f"Force change toward the partner ({FORCE})", fontsize=7.8)
    ax.tick_params(labelsize=7.6)
    ax.text(len(quantities) - 0.27, -76, "pushed apart", fontsize=7.2, color=INK, ha="right", va="bottom")
    ax.text(len(quantities) - 0.27, 4, "pulled together", fontsize=7.2, color=INK, ha="right", va="bottom")
    for px, py, letter in ((0.008, top(0.04), "a"), (0.355, top(0.04), "b"), (0.665, top(0.04), "c")):
        panel_label(fig, px, py, letter)
    extra = 2.75
    new = grow_below(fig, extra)
    reference_panel([fig.add_axes((0.085 + i * 0.31, 0.62 / new, 0.275, 1.70 / new)) for i in range(3)])
    panel_label(fig, 0.008, (extra - 0.04) / new, "d")
    for ax in fig.axes:
        embolden(ax)
    save(fig, "Figure4")


# ------------------------------------------------------------------------------------------------ Figure 3
def closed_profile(pdb="7UA3"):
    """The computed positions of the proton on the O...O line of a closed site without Ca2+ (values.closed_line)."""
    line = V.closed_line(pdb)
    return dict(R=line["R"], q=line["q"], E=line["E"], partial=False)


def two_examples(fig, y, h):
    """A.  y: lower edge of the strip (inches); h: its height."""
    figure_w, figure_h = fig.get_size_inches()
    over = inch_axes(fig, 0, y, figure_w, h)
    half, per_q, plot_h, plot_y = 5.2, 0.25, 1.95, 0.62                          # both plots: q from -half to half, inches per A of q, size
    row = plot_y + plot_h + 0.42                                                 # the glutamates, their facing oxygens and the proton
    box_w, box_h, r_o, r_h = 0.47, 0.33, 0.085, 0.062
    human = V.model("7UA4")
    cases = (dict(closed_profile(), title=f"Closed channel, no {CA} (7UA3)", cx=2.20, tunnels=False, draw=human["R"]),
             dict(R=human["R"], q=np.asarray(human["q"]), E=np.asarray(human["E"]), partial=False, title=f"Open channel, {CA} bound (7UA4)",
                  cx=5.70, tunnels=True))
    for c in cases:
        R, q, E, cx = c["R"], c["q"], c["E"], c["cx"]
        Rd = c.get("draw", R)
        left = cx - half * per_q                                                 # the E3848 oxygen stands over q = -R, the E3922 oxygen over q = +R
        ax = fig.add_axes((left / figure_w, (y + plot_y) / figure_h, 2 * half * per_q / figure_w, plot_h / figure_h))
        at = lambda value: left + (value + half) * per_q                         # noqa: E731  (q to inches in the strip)
        for name, where, colour, fill, side in (("E3848", -Rd, TEAL, TEAL_LIGHT, -1), ("E3922", Rd, ORANGE, ORANGE_LIGHT, 1)):
            oxygen = np.array((at(where), row))
            centre = oxygen + (side * (0.17 + box_w / 2), 0.0)
            over.plot(*zip(centre, oxygen), color=INK, lw=1.35, zorder=2)
            over.add_patch(FancyBboxPatch(centre - (box_w / 2, box_h / 2), box_w, box_h, boxstyle="round,pad=0,rounding_size=0.05", fc=fill,
                                          ec=colour, lw=1.35, zorder=3))
            over.text(*centre, name, fontsize=9.2, color=INK, ha="center", va="center", zorder=4)
            over.add_patch(Circle(oxygen, r_o, fc=OXYGEN, ec=INK, lw=0.9, zorder=5))
            over.text(*oxygen, "O", fontsize=7.4, color="white", ha="center", va="center", zorder=6)
        ends = (-(Rd - 2.0), Rd - 2.0)                                             # the proton 1.0 A from the oxygen of E3848, of E3922
        over.plot([at(ends[1]) + r_h, at(Rd) - r_o], [row, row], color=INK, lw=1.6, zorder=2, solid_capstyle="butt")
        if c["tunnels"]:                                                         # within reach of a hydrogen bond; the proton arrives at E3848
            over.plot([at(-Rd) + r_o, at(ends[1]) - r_h], [row, row], color=PURPLE, lw=1.35, ls=(0, (2.2, 1.8)), zorder=1)
            over.add_patch(Circle((at(ends[0]), row), r_h, fc="white", ec=INK, lw=1.05, ls=(0, (2, 1.5)), zorder=5))
            over.text(at(ends[0]), row, "H", fontsize=6.6, color=INK, ha="center", va="center", zorder=6)
            over.annotate("", xy=(at(ends[0]), row - .138), xytext=(at(ends[1]), row - .138), arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=1.3, shrinkA=0, shrinkB=0,mutation_scale=10))
        over.add_patch(Circle((at(ends[1]), row), r_h, fc="white", ec=INK, lw=1.05, zorder=5))
        over.text(at(ends[1]), row, "H", fontsize=6.6, color=INK, ha="center", va="center", zorder=6)
        over.text(cx, row + 0.14, f"O···O {R:.2f} Å", fontsize=8.4, color=INK, ha="center", va="bottom")
        over.text(cx, h - 0.05, c["title"], fontsize=10.2, color=INK, ha="center", va="top")
        # the computed energies, both plots on one energy scale
        fine = np.linspace(q[0], q[-1], 400)
        ax.plot(fine, PchipInterpolator(q, E)(fine), color=PURPLE, lw=1.5 if c["partial"] else 1.8, ls=(0, (3, 2)) if c["partial"] else "-")
        ax.plot(q, E, "o", ms=3.2 if c["partial"] else 1.9, mfc="white", mec=PURPLE, mew=0.9 if c["partial"] else 0.6, zorder=4)
        ax.set_xlim(-half, half); ax.set_xticks([-4, -2, 0, 2, 4])               # the same axes in both plots
        ax.set_ylim(-5, 118); ax.set_yticks([0, 50, 100])
        ax.set_ylabel(f"Energy\n({KCAL})"); ax.set_xlabel("E3848 ← $q$ (Å) → E3922", fontsize=8.7)
        k_l, k_r = int(np.argmin(np.where(q < 0, E, np.inf))), int(np.argmin(np.where(q > 0, E, np.inf)))   # the two wells
        peak = k_l + int(np.argmax(E[k_l:k_r + 1]))
        ax.plot(q[k_r], E[k_r], "o", ms=4.8, mfc=PURPLE, mec=INK, mew=0.6, zorder=6)   # the proton, on E3922
        barrier = E[peak] - E[k_r]
        words = f"above {barrier:.0f}" if c["partial"] else (f"{barrier:.1f}" if barrier < 10 else f"{barrier:.0f}")

        def gauge(axis, x, size):                                                # the barrier as a vertical line from the well to the top
            for level, start in ((E[k_r], q[k_r]), (E[peak], q[peak])):
                axis.plot([start, x], [level, level], color=INK, lw=0.7, ls=(0, (2.2, 1.8)), zorder=2)
            arrow(axis, (x, E[k_r]), (x, E[peak]), color=INK, width=1.2, size=size, style="<|-|>", zorder=5)

        if c["tunnels"]:                                                         # the barrier is small on this scale: an inset shows it
            inset = ax.inset_axes((0.05, 0.45, 0.50, 0.50))
            inset.plot(fine, PchipInterpolator(q, E)(fine), color=PURPLE, lw=1.8)
            inset.plot(q, E, "o", ms=2.6, mfc="white", mec=PURPLE, mew=0.7, zorder=4)
            inset.plot(q[k_r], E[k_r], "o", ms=5.2, mfc=PURPLE, mec=INK, mew=0.6, zorder=6)
            inset.set_xlim(-0.75, 2.35); inset.set_ylim(E[k_r] - 3.5, E[peak] + 3.0)
            inset.set_xticks([]); inset.set_yticks([])
            for side in inset.spines.values():
                side.set_visible(True); side.set_linewidth(0.9)
            gauge(inset, 1.32, 7)
            inset.text(1.42, (E[k_r] + E[peak]) / 2, words, fontsize=8.7, color=INK, ha="left", va="center")
            inset.text(q[k_r] - 0.05, E[k_r] - 0.7, "H$^+$", fontsize=8.4, color=INK, ha="center", va="top")
            ax.indicate_inset_zoom(inset, edgecolor=INK, alpha=1.0, lw=0.8)
            embolden(inset)
        else:
            ax.text(q[k_r] + 0.35, E[k_r] + 3.0, "H$^+$", fontsize=8.7, color=INK, ha="left", va="bottom")
            gauge(ax, 4.2, 8)
            ax.text(4.42, (E[k_r] + E[peak]) / 2, words, fontsize=8.7, color=INK, ha="left", va="center", rotation=90)
        embolden(ax)
    embolden(over)


def bottom_row(fig, y):
    """C and D, two plots of the size of A and B and under them.
    C  time to cross at 310 K against the O...O distance: A (7UA3, closed, square) and B (7UA4, open, circle), as in Figure 1D; the rate is
       (kT/h) <T> / Q (crossing_time.py) with the computed wall of the E3922 well; dashed lines at 1 ms and at the age of the universe.
    D  the transmitted flux of 7UA4 against the energy, the part below the barrier top shaded.
    y: lower edge of the row (inches)."""
    figure_w, figure_h = fig.get_size_inches()
    w, h, y0 = 2.6, 1.95, 0.62
    lefts = (0.90, 4.40)                                                         # under the plots of A and B
    c_ax = fig.add_axes((lefts[0] / figure_w, (y + y0) / figure_h, w / figure_w, h / figure_h))
    e_ax = fig.add_axes((lefts[1] / figure_w, (y + y0) / figure_h, w / figure_w, h / figure_h))
    times = {"7UA3 (A)": V.crossing("7UA3")["H"]["time_s"], "7UA4 (B)": V.crossing("7UA4")["H"]["time_s"]}
    year = 3.156e7
    floor = 1e-16                                                                # the foot of the bars on the log axis
    c_ax.axhline(1e-3, color=GREY, lw=0.9, ls=(0, (3, 2)), zorder=1)             # reference time
    c_ax.text(1.55, 1e-3 * 4, "1 ms", fontsize=7.6, color=INK, ha="right", va="bottom")
    for x, key in ((0, "7UA3 (A)"), (1, "7UA4 (B)")):
        value = times[key]
        c_ax.bar(x, value - floor, bottom=floor, width=0.55, color=PURPLE, alpha=0.85, edgecolor=INK, lw=0.8, zorder=3)
        words = f"{value * 1e12:.2f} ps" if value < 1e-9 else f"10$^{{{np.log10(value / year):.0f}}}$ years"
        c_ax.text(x, value * 30, words, fontsize=8.4, color=INK, ha="center", va="bottom")
    c_ax.set_yscale("log"); c_ax.set_ylim(floor, 1e62); c_ax.minorticks_off()
    c_ax.set_yticks([1e-12, 1, 1e12, 1e24, 1e36, 1e48])
    c_ax.set_yticklabels(["1 ps", "1 s", "10$^{12}$ s", "10$^{24}$ s", "10$^{36}$ s", "10$^{48}$ s"])
    c_ax.set_xlim(-0.6, 1.6); c_ax.set_xticks([0, 1])
    c_ax.set_xticklabels(["7UA3\nclosed", "7UA4\nopen"], linespacing=1.05)        # Ca2+ named in the titles of A and B
    c_ax.set_ylabel("Mean waiting time for\nproton transfer at 310 K")
    m = V.model("7UA4", spectrum=True)
    kbt = 0.00198720425864083 * 310.0
    spectrum = m["spectrum"]["H"]
    energy = np.array(spectrum["energy_kcal_mol"])
    weights = np.exp(-energy / kbt)
    flux = np.array(spectrum["transmission"]) * weights / np.trapezoid(weights, energy)
    flux = flux / flux.max()
    top = m["barrier"]
    below = energy < top
    e_ax.fill_between(energy[below], flux[below], color=PURPLE, alpha=0.28, lw=0, zorder=2)
    e_ax.plot(energy, flux, color=PURPLE, lw=1.8, zorder=4)
    e_ax.axvline(top, color=GREY, lw=0.9, ls=(0, (3, 2)), zorder=1)
    e_ax.text(top - 0.12, 1.08, "barrier peak", fontsize=8.4, color=INK, ha="right", va="center")
    e_ax.text(1.75, 0.45, f"{m['below']:.1f}%\ntunnels", fontsize=9.6, color=INK, ha="center", va="center", fontweight="bold", linespacing=1.05)
    e_ax.set_xlim(0, 7.5); e_ax.set_ylim(0, 1.15); e_ax.set_xticks([0, 2, 4, 6])
    e_ax.set_xlabel(f"Energy above the E3922 well\n({KCAL})", linespacing=1.05)
    e_ax.set_ylabel("Proton flux to E3848\nat 310 K (norm.)")
    # inset: the computed barrier of 7UA4 with its zero at the bottom of the E3922 well (where the proton starts) and the barrier top,
    # both on the scale of the energy axis of D
    q, E = np.asarray(m["q"]), np.asarray(m["E"])
    k_r = int(np.argmin(np.where(q > 0, E, np.inf)))
    E = E - E[k_r]
    curve = PchipInterpolator(q, E)
    fine = np.linspace(-0.75, q[-1], 400)
    ins = e_ax.inset_axes((0.665, 0.34, 0.325, 0.62))                             # its tick labels clear of the barrier-top line of D
    ins.plot(fine, curve(fine), color=PURPLE, lw=1.4, zorder=3)
    ins.plot(q[k_r], 0.0, "o", ms=4.2, mfc=PURPLE, mec=INK, mew=0.5, zorder=6)
    for level_line in (0.0, top):
        ins.axhline(level_line, color=GREY, lw=0.8, ls=(0, (3, 2)), zorder=2)
    ins.text(q[k_r] - 0.12, -0.35, "E3922\nwell", fontsize=6.8, color=INK, ha="center", va="top", linespacing=1.0)
    left_of_well = fine[fine < q[k_r]]
    q_peak = left_of_well[int(np.argmax(curve(left_of_well)))]
    ins.text(q_peak, top + 0.35, "peak", fontsize=6.8, color=INK, ha="center", va="bottom")
    ins.set_xlim(-0.75, q[-1] + 0.05); ins.set_ylim(-2.4, 6.2)
    ins.set_xticks([]); ins.set_yticks([0, top]); ins.set_yticklabels(["0", f"{top:.1f}"], fontsize=7.0)
    ins.tick_params(length=2, pad=1.5)
    for side in ins.spines.values():
        side.set_visible(True); side.set_linewidth(0.8)
    ins.set_title("barrier of B", fontsize=7.4, color=INK, pad=2.5)
    for a in (c_ax, e_ax, ins):
        embolden(a)
    return y0 + h                                                                # upper end of the row


def figure3():
    height = 6.85
    fig = plt.figure(figsize=(7.2, height), dpi=600, facecolor="white")
    two_examples(fig, 3.08, 3.72)                                                # A and B
    top = bottom_row(fig, 0.0)                                                   # C, D
    panel_label(fig, 0.008, 1 - 0.04 / height, "a")
    panel_label(fig, 3.78 / 7.2, 1 - 0.04 / height, "b")
    for x, letter in ((0.008, "c"), (3.78, "d")):
        panel_label(fig, x / 7.2, (top + 0.32) / height, letter)
    save(fig, "Figure3")


if __name__ == "__main__":
    wanted = sys.argv[3:] or ["1", "2", "3", "4"]
    todo = {"1": figure1, "2": figure2, "3": figure3, "4": figure4}
    for key in wanted:
        todo[key]()
