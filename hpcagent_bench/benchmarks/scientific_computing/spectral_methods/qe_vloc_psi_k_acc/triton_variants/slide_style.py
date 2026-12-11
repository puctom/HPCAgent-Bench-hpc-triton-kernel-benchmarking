"""Slide versions of the figures: the team's colours (team_plots/style.py) in a 16:9 slide layout.

The report figures stay team_plots/style.py's one-column serif figures. For slides, the same colours and data go
into a wide, sans-serif layout with a one-line takeaway as the title, a subtitle saying what is plotted, and a
footer with the setup (as in Yagiz's lavaMD slides): ``fig, ax = figure(); ...; finish(fig, name, title, sub)``.
"""

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt

from team_plots import style

INK, INK2, GRID, AXIS = style.TEXT, style.TEXT2, style.GRID, style.AXIS
SETUP = ("NVIDIA GeForce RTX 5060 Ti (sm_120, 36 SMs, 32 MiB L2, 448 GB/s, fp64 1/64 rate) · driver 615.71 · "
         "Triton 3.8.0, PyTorch 2.14.1 (CUDA 13.0)")


def use() -> None:
    mpl.rcParams.update({
        "font.family": ["Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 17, "axes.titlesize": 20, "axes.labelsize": 17, "xtick.labelsize": 15, "ytick.labelsize": 15,
        "legend.fontsize": 15, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK2, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "axes.axisbelow": True,
        "figure.facecolor": "white", "axes.facecolor": "white", "legend.frameon": False, "lines.linewidth": 2.5,
        "xtick.major.size": 0, "ytick.major.size": 0, "xtick.major.pad": 7, "ytick.major.pad": 7,
        "pdf.fonttype": 42, "hatch.linewidth": 1.2,
    })


def figure(left=0.08, right=0.97, top=0.80, bottom=0.17, **kw):
    fig, ax = plt.subplots(figsize=(13.33, 7.5), **kw)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom)
    return fig, ax


def finish(fig, path, title, subtitle, footer="", setup=True):
    """Title (the takeaway), subtitle (what is plotted, units), footer (sources, setup); writes .png and .pdf."""
    fig.text(0.012, 0.975, title, ha="left", va="top", fontsize=25, fontweight="bold", color=INK)
    fig.text(0.012, 0.905, subtitle, ha="left", va="top", fontsize=17, color=INK2)
    import textwrap
    lines = []
    for x in (footer, SETUP if setup else ""):
        for para in x.split("\n") if x else []:
            lines += textwrap.wrap(para, 150) or [""]
    foot = "\n".join(lines)
    if foot:
        fig.text(0.012, 0.012, foot, ha="left", va="bottom", fontsize=11.5, color=INK2, linespacing=1.45)
    p = pathlib.Path(path).with_suffix("")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p.with_suffix(".png"), dpi=150)
    fig.savefig(p.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", p.with_suffix(".png"))
