"""Shared style and drawing helpers for the paper figures."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent
TEAL, ORANGE, BLUE, CALCIUM, OXYGEN, PURPLE = "#1B9E8A", "#E8833A", "#3B6FB6", "#D62839", "#D9372B", "#8E24AA"
TEAL_LIGHT, ORANGE_LIGHT, BLUE_LIGHT = "#D5EEE9", "#FBE3CF", "#D8E4F4"
INK, GREY, PALE = "#1A1A1A", "#7A7A7A", "#C9C9C9"
CA = r"Ca$^{2\!+}$"
KCAL = r"kcal mol$^{-1}$"
FORCE = r"kcal mol$^{-1}$ Å$^{-1}$"
plt.rcParams.update({"font.family": "Arial", "font.size": 7, "pdf.fonttype": 42, "mathtext.default": "regular",
                     "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                     "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelsize": 7, "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.2,
                     "legend.frameon": False})


def arrow(ax, start, end, color=INK, width=0.9, bend=0.0, dashed=False, size=7, zorder=6, style="-|>"):
    patch = FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=size, lw=width, color=color,
                            connectionstyle=f"arc3,rad={bend}", linestyle=(0, (3, 2)) if dashed else "-",
                            shrinkA=0, shrinkB=0, zorder=zorder)
    ax.add_patch(patch)
    return patch


def panel_label(fig, x, y, letter):
    fig.text(x, y, letter.upper(), fontsize=10, fontweight="bold", va="top", ha="left", color=INK)


def blank(fig, bounds, xlim=(0, 1), ylim=(0, 1), equal=False):
    ax = fig.add_axes(bounds)
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.axis("off")
    if equal:
        ax.set_aspect("equal")
    return ax


def render_axes(fig, bounds, path, record_px, half_height, size, margin_A, frame=False):
    """Place a PyMOL render cropped around its atoms. bounds = (x0, y_top, width); returns axes, px-shift, px/Å."""
    unit = size[1] / (2 * half_height)
    points = np.asarray(record_px)
    left, top, right, bottom = margin_A
    low = np.floor(points.min(axis=0) - np.array((left, top)) * unit).astype(int).clip(0)
    high = np.ceil(points.max(axis=0) + np.array((right, bottom)) * unit).astype(int)
    image = plt.imread(path)[low[1]:high[1], low[0]:high[0]]
    height, width = image.shape[:2]
    figure_width, figure_height = fig.get_size_inches()
    x0, y_top, w = bounds
    h = w * figure_width / figure_height * height / width
    ax = fig.add_axes((x0, y_top - h, w, h))
    ax.imshow(image, zorder=2)
    ax.set_xlim(0, width); ax.set_ylim(height, 0); ax.axis("off")
    if frame:
        ax.plot([0, width, width, 0, 0], [0, 0, height, height, 0], color=PALE, lw=0.6, clip_on=False, zorder=9)
    return ax, low, unit, (width, height)


def site_schematic(ax, center=(0, 0), s=1.0, proton="left", weights=None, title=None, text=True, fontsize=6.5):
    """Box-style map of the site: two carboxylates on top, calcium in the middle, T4931 carbonyl below."""
    cx, cy = center
    left, right, bottom, calcium = (np.array(p) for p in ((cx - 1.55 * s, cy + 0.95 * s), (cx + 1.55 * s, cy + 0.95 * s),
                                                           (cx, cy - 1.75 * s), (cx, cy - 0.35 * s)))
    weights = weights or {}
    boxes = (("E3848", left, TEAL, TEAL_LIGHT, "COOH" if proton == "left" else "COO$^-$"),
             ("E3922", right, ORANGE, ORANGE_LIGHT, "COOH" if proton == "right" else "COO$^-$"),
             ("T4931", bottom, BLUE, BLUE_LIGHT, "C=O"))
    for name, point, color, _, _ in boxes:
        ax.plot(*zip(calcium, point), color=weights.get(name, (GREY, 0.8))[0], lw=weights.get(name, (GREY, 0.8))[1],
                ls=(0, (2.5, 1.8)) if name not in weights else "-", zorder=1, solid_capstyle="round")
    ax.plot(*zip(left, right), color=PURPLE, lw=0.9, ls=(0, (2.5, 1.8)), zorder=1)
    for name, point, color, fill, group in boxes:
        width, height = 1.55 * s, 0.86 * s
        ax.add_patch(FancyBboxPatch(point - (width / 2, height / 2), width, height, boxstyle=f"round,pad=0,rounding_size={0.16 * s}",
                                    fc=fill, ec=color, lw=0.9, zorder=3))
        if text:
            ax.text(point[0], point[1] + 0.17 * s, name, fontsize=fontsize, fontweight="bold", color=color, ha="center", va="center", zorder=4)
            ax.text(point[0], point[1] - 0.20 * s, group, fontsize=fontsize - 0.3, color=INK, ha="center", va="center", zorder=4)
    ax.add_patch(Circle(calcium, 0.36 * s, fc=CALCIUM, ec=INK, lw=0.5, zorder=4))
    if text:
        ax.text(*calcium, CA, fontsize=fontsize - 0.8, color="white", ha="center", va="center", zorder=5, fontweight="bold")
    spot = (left + (1.13 * s, 0)) if proton == "left" else (right - (1.13 * s, 0))
    ax.add_patch(Circle(spot, 0.19 * s, fc="white", ec=INK, lw=0.7, zorder=5))
    if text:
        ax.text(*spot, "H", fontsize=fontsize - 1.2, color=INK, ha="center", va="center", zorder=6)
    if title:
        ax.text(cx, cy + 1.85 * s, title, fontsize=fontsize + 0.5, fontweight="bold", color=INK, ha="center", va="center")
    return {"E3848": left, "E3922": right, "T4931": bottom, "Ca": calcium, "H": spot}
