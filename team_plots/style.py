"""Shared plot style of the team's report figures: colours, fonts, figure sizes, axes, saving.

Import it in every plot script so all figures look the same:

    from team_plots import style
    style.use()                                  # fonts and sizes, once per script
    fig, ax = plt.subplots(figsize=style.size("column", 0.6))
    ...
    style.axes(ax, grid="x")
    style.save(fig, "figures/my_plot")         # writes my_plot.pdf (for LaTeX) and my_plot.png (preview)

Colours follow the ENTITY, never its position in a plot: Triton is always blue, Numba always orange, and so on
(``FRAMEWORK``). A plot that shows only some of them does not repaint the rest. Presets have their own fixed
colours (``PRESET``). Versions of one kernel are ordered, so they use one hue from light (old) to dark (new)
(``ramp``).
"""

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt

# --- Colours --------------------------------------------------------------------------------------------------
#: Categorical palette, colour-blind checked (8 hues; use them in this order, never generate a 9th).
SERIES = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES

#: Fixed colour per implementation. Add new ones with a hue not used yet.
FRAMEWORK = {
    "triton": BLUE,
    "numba": ORANGE,
    "cupy": AQUA,
    "torch": YELLOW,
    "cuda": MAGENTA,
    "cusparse": GREEN,
    "cublas": GREEN,
    "c": VIOLET,
    "numpy": RED,
}
#: Fixed colour per preset.
PRESET = {"S": AQUA, "M": BLUE, "L": YELLOW, "XL": ORANGE}

#: Sequential blue ramp (light -> dark) for ordered things such as versions v0, v1, ... of one kernel.
BLUE_RAMP = (
    "#84b9f3",
    "#6aabf1",
    "#519ced",
    "#338ced",
    "#257de0",
    "#2370cd",
    "#1b64be",
    "#1757ac",
    "#0f4a96",
    "#0e3d7e",
)

TEXT = "#191919"  # titles, labels, values
TEXT2 = "#666666"  # axis ticks, axis titles, legend, roofs
GRID = "#e7e7e7"  # grid lines
AXIS = "#c2c2c2"  # baseline / axis line
INSIDE_DARK = "#0b0b0b"  # text inside a yellow fill (white everywhere else)

# --- Sizes ------------------------------------------------------------------------------------------------------
#: Widths in inches. The course template (Pueschel, ICASSP-style two columns) asks for ONE-column plots: "column"
#: is its column width (86 mm). Check it in the report with \the\columnwidth and change it here if it differs.
#: "text" (full page width) only for an exception you can justify; the template says not to use it.
WIDTH = {"column": 3.39, "text": 7.0}
FONT_SIZE = 8  # pt; readable, but smaller than the report's text font (template: "typically smaller")
SMALL = 7  # pt; tick labels, point / bar labels, legend. Nothing in a figure is smaller than this.


def size(width: str = "column", aspect: float = 0.62) -> tuple[float, float]:
    """Figure size (inches) for a figure ``width`` ("column" or "text") wide, height = aspect * width."""
    w = WIDTH[width]
    return w, w * aspect


def ramp(n: int) -> list[str]:
    """``n`` colours of the blue ramp, light -> dark, spread over the whole ramp (for n ordered items)."""
    if n == 1:
        return [BLUE]
    return [BLUE_RAMP[round(i * (len(BLUE_RAMP) - 1) / (n - 1))] for i in range(n)]


def color(name: str, i: int = 0) -> str:
    """Fixed colour of a framework or preset; anything else takes the i-th categorical colour."""
    key = name.lower()
    if key in FRAMEWORK:
        return FRAMEWORK[key]
    if name in PRESET:
        return PRESET[name]
    if i >= len(SERIES):
        raise ValueError(f"more than {len(SERIES)} categories: fold the rest into 'other' or split the figure")
    return SERIES[i]


# --- Matplotlib setup -------------------------------------------------------------------------------------------
def use() -> None:
    """Set fonts and line widths for all figures of the script (serif text that matches a LaTeX paper)."""
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": FONT_SIZE,
            "axes.titlesize": FONT_SIZE,
            "axes.labelsize": FONT_SIZE,
            "xtick.labelsize": SMALL,
            "ytick.labelsize": SMALL,
            "legend.fontsize": SMALL,
            "axes.linewidth": 0.6,
            "lines.linewidth": 1.2,
            "lines.markersize": 4.5,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": TEXT2,
            "axes.titlecolor": TEXT,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "text.color": TEXT,
            "legend.frameon": False,
            "pdf.fonttype": 42,  # embed TrueType fonts (journals reject Type 3)
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
        }
    )


def axes(ax: plt.Axes, grid: str = "both") -> None:
    """Recessive axes: no top/right spines, light grid behind the data. grid: "x", "y", "both" or "none"."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=2, width=0.6)
    if grid != "none":
        ax.grid(axis=grid, which="major", color=GRID, linewidth=0.5)
    ax.set_axisbelow(True)


def heading(ax: plt.Axes, title: str, quantity: str) -> None:
    """Pueschel-style heading above the plot, left-aligned: a bold title (what was measured, where) and below
    it the plotted quantity with its unit, horizontal ("Performance [Gflop/s] vs. ..."), instead of a rotated
    y-axis label."""
    ax.set_ylabel("")
    for text, rise, color, weight in ((quantity, 4, TEXT2, "normal"), (title, 4 + 1.45 * FONT_SIZE, TEXT, "bold")):
        if text:
            ax.annotate(
                text,
                (0, 1),
                xycoords="axes fraction",
                xytext=(0, rise),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=FONT_SIZE,
                color=color,
                fontweight=weight,
            )


def save(fig: plt.Figure, path: str | pathlib.Path) -> None:
    """Write ``path``.pdf (vector, for LaTeX) and ``path``.png (300 dpi, for slides / quick look)."""
    p = pathlib.Path(path).with_suffix("")
    p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p.with_suffix(".pdf"))
    fig.savefig(p.with_suffix(".png"), dpi=300)
    print(f"wrote {p}.pdf and {p}.png")
