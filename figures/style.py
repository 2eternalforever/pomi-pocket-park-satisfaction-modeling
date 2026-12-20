"""Shared typography, panel layout and legend helpers."""

import numpy as np, matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

W = 7.26
INK, GREY, STONE, LINE, STRIP = "#1A1A1A", "#7A7A7A", "#A6A6A6", "#D9D9D9", "#E6E6E6"
BLUE, SKY, PALE = "#2166AC", "#92C5DE", "#D6E8F3"
RED, SALMON, BLUSH = "#D6604D", "#F4A582", "#FBE3D8"
GOLD, VIOLET = "#E0A23B", "#8E7CC3"
LIKERT = {1: "#B2182B", 2: "#F4A582", 3: "#DEDEDE", 4: "#92C5DE", 5: "#2166AC"}
DOT = {**LIKERT, 3: "#BDBDBD"}
GROUP = ("#C4473A", "#5CA8DC")
MODEL = {"GPR": RED, "Random forest": GOLD, "Linear regression": BLUE, "SVR": VIOLET}
SEQ = LinearSegmentedColormap.from_list(
    "s", ["#F7FBFF", "#D6E6F4", "#ABCFE5", "#6AADD5", "#3787C0", "#105BA4"]
)

SAT = ["Accessibility", "Comfort", "Cleanliness", "Safety", "Greenery", "Maintenance"]
FAC = [
    "Seating",
    "Fitness equipment",
    "Children’s facilities",
    "Shade",
    "WiFi",
    "Art installations",
    "Plant diversity",
    "Privacy",
]
IMP = ["Stress relief", "Community interaction", "Community quality"]
AGES = ["18–25", "26–35", "36–45", "46–55", "56–65", "66+"]

plt.rcParams.update(
    {
        "font.family": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 6.5,
        "text.color": "black",
        "mathtext.fontset": "custom",
        "mathtext.it": "Arial:italic",
        "mathtext.rm": "Arial",
        "axes.labelsize": 7,
        "axes.labelcolor": "black",
        "axes.labelpad": 2.5,
        "axes.edgecolor": "black",
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.unicode_minus": True,
        "xtick.labelsize": 6.5,
        "ytick.labelsize": 6.5,
        "xtick.color": "black",
        "ytick.color": "black",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2,
        "ytick.major.pad": 2,
        "legend.frameon": False,
        "savefig.facecolor": "white",
        "pdf.fonttype": 42,
    }
)


class Page:
    def __init__(s, h):
        s.h = h
        s.fig = plt.figure(figsize=(W, h))

    def ax(s, x, y, w, h, out=0, **k):
        """Position axes in inches from the upper left of the page."""
        a = s.fig.add_axes([x / W, 1 - (y + h) / s.h, w / W, h / s.h], **k)
        if out:
            for sp in ("left", "bottom"):
                a.spines[sp].set_position(("outward", out))
        return a

    def text(s, x, y, t, **k):
        k.setdefault("va", "baseline")
        return s.fig.text(x / W, 1 - y / s.h, t, **k)

    def tag(s, x, y, letter, title=""):
        s.text(x, y, letter, fontsize=8, fontweight="bold")
        if title:
            s.text(x + 0.15, y, title, fontsize=7)

    def rect(s, x, y, w, h, **k):
        k.setdefault("lw", 0)
        s.fig.add_artist(
            Rectangle((x / W, 1 - (y + h) / s.h), w / W, h / s.h, transform=s.fig.transFigure, **k)
        )

    def width(s, t):
        return t.get_window_extent(s.fig.canvas.get_renderer()).width / s.fig.dpi

    def key(s, x, y, items, gap=0.16, fs=6.5, mark="s"):
        """Draw a horizontal legend and return its right edge."""
        for c, t in items:
            if mark == "s":
                s.rect(x, y - 0.075, 0.09, 0.09, fc=c)
            elif mark == "o":
                s.fig.add_artist(
                    plt.Line2D(
                        [(x + 0.045) / W],
                        [1 - (y - 0.03) / s.h],
                        marker="o",
                        ms=4.2,
                        mfc=c,
                        mec="none",
                        transform=s.fig.transFigure,
                    )
                )
            else:
                s.fig.add_artist(
                    plt.Line2D(
                        [x / W, (x + 0.16) / W],
                        [1 - (y - 0.03) / s.h] * 2,
                        color=c,
                        lw=1.3,
                        transform=s.fig.transFigure,
                    )
                )
                x += 0.07
            x += 0.13
            x += s.width(s.text(x, y, t, fontsize=fs)) + gap
        return x - gap

    def strip(s, x, y, w, t, h=0.17):
        """Draw the panel heading."""
        s.rect(x, y, w, h, fc=STRIP)
        s.text(x + w / 2, y + h / 2 + 0.03, t, ha="center", fontsize=6.5)

    def canvas(s):
        a = s.fig.add_axes([0, 0, 1, 1])
        a.set_xlim(0, W)
        a.set_ylim(s.h, 0)
        a.axis("off")
        return a


def bare(a, *sides):
    for sd in sides:
        a.spines[sd].set_visible(False)
        a.tick_params(**{"axis": "y" if sd == "left" else "x", "length": 0})


def box(a):
    for sp in a.spines.values():
        sp.set_visible(True)


def bracket(a, x0, x1, y, text, d=1.0, **k):
    a.plot([x0, x0, x1, x1], [y - d, y, y, y - d], color="black", lw=0.6, clip_on=False)
    a.text((x0 + x1) / 2, y + d * 0.4, text, ha="center", va="bottom", fontsize=6.5, **k)


def matrix(a, m, xl, yl, lo, hi, mask=None, fs=6, rot=45, ring=(), fmt="{:.2f}"):
    m = np.asarray(m, float)
    mk = np.zeros(m.shape, bool) if mask is None else mask
    im = a.pcolormesh(
        np.arange(m.shape[1] + 1) - 0.5,
        np.arange(m.shape[0] + 1) - 0.5,
        np.ma.array(m, mask=mk),
        cmap=SEQ,
        vmin=lo,
        vmax=hi,
        edgecolor="white",
        linewidth=0.8,
    )
    for (i, j), v in np.ndenumerate(m):
        if not mk[i, j]:
            a.text(
                j,
                i + 0.03,
                fmt.format(v),
                ha="center",
                va="center",
                fontsize=fs,
                color="white" if (v - lo) / (hi - lo) > 0.62 else "black",
            )
    for i, j in ring:
        a.add_patch(Rectangle((j - 0.5, i - 0.5), 1, 1, fill=False, ec="black", lw=1.1, zorder=5))
    a.set(xlim=(-0.5, m.shape[1] - 0.5), ylim=(m.shape[0] - 0.5, -0.5))
    a.set_xticks(
        range(len(xl)), xl, rotation=rot, ha="right" if rot else "center", rotation_mode="anchor"
    )
    a.set_yticks(range(len(yl)), yl)
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(False)
    return im


def cbar(P, im, x, y, w, h, ticks, label, horizontal=False):
    c = P.ax(x, y, w, h)
    b = P.fig.colorbar(
        im, cax=c, orientation="horizontal" if horizontal else "vertical", ticks=ticks
    )
    b.outline.set_linewidth(0.5)
    c.tick_params(labelsize=6, length=2, width=0.5)
    if horizontal:
        P.text(x + w / 2, y - 0.05, label, ha="center", fontsize=6.5)
    else:
        P.text(x - 0.02, y - 0.06, label, ha="left", fontsize=6.5)


def swarm(v, width=0.32, step=0.06, bins=0.07):
    """Offset coincident points reproducibly."""
    v = np.asarray(v)
    out = np.zeros(len(v))
    b = np.round(v / bins)
    for u in np.unique(b):
        ix = np.where(b == u)[0]
        n = len(ix)
        o = (np.arange(n) - (n - 1) / 2) * step
        if n > 1 and o.max() > width:
            o *= width / o.max()
        out[ix] = o
    return out
