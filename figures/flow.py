"""Draw the study and analysis workflows (Figures 1–2)."""

import re
from matplotlib.patches import Polygon, Rectangle
from style import *

FAM, FS, LH = ["Arial"], 8, 0.14
K, HEAD, PANEL, INNER, EDGE = "black", "#CADBEA", "#F5F5F5", "#E6E6E6", "#7F7F7F"
STYLE = {"*": dict(fontweight="bold"), "_": dict(fontstyle="italic"), "": {}}


class Flow:
    def __init__(s, h):
        s.P = Page(h)
        s.a = s.P.canvas()
        s.fig = s.P.fig
        s.fig.set_dpi(600)
        s.r = s.fig.canvas.get_renderer()

    def width(s, t, m, fs):
        def g(q):
            o = s.a.text(0, 0, q.replace(" ", "\u00a0"), fontsize=fs, family=FAM, **STYLE[m])
            e = o.get_window_extent(s.r).width
            o.remove()
            return e

        return (g(t + "n") - g("n")) / s.fig.dpi

    def text(s, x, y, t, fs=FS):
        """Center each line and parse *bold* and _italic_ spans."""
        rows = t.split("\n")
        for i, q in enumerate(rows):
            seg = [
                (p.strip(p[0]), p[0]) if p[0] in "*_" and p[-1] == p[0] else (p, "")
                for p in re.findall(r"\*[^*]+\*|_[^_]+_|[^*_]+", q)
            ]
            ws = [s.width(p, m, fs) for p, m in seg]
            xx = x - sum(ws) / 2
            for (p, m), d in zip(seg, ws):
                s.a.text(
                    xx,
                    y + (i - (len(rows) - 1) / 2) * LH + 0.04 * fs / 8,
                    p.replace(" ", "\u00a0"),
                    fontsize=fs,
                    family=FAM,
                    color=K,
                    va="baseline",
                    zorder=6,
                    **STYLE[m],
                )
                xx += d

    def rect(s, x, y, w, h, fc, ec=K, z=3, lw=1.0, **k):
        s.a.add_patch(Rectangle((x, y), w, h, fc=fc, ec=ec, lw=lw, zorder=z, **k))

    def head(s, x, y, w, h, t, fs=FS + 1):
        s.rect(x, y, w, h, HEAD)
        s.text(x + w / 2, y + h / 2, t, fs)

    def box(s, x, y, w, h, t):
        s.rect(x, y, w, h, "white", EDGE)
        s.text(x + w / 2, y + h / 2, t)

    def panel(s, x, y, w, h, fc=PANEL, z=1):
        s.rect(x, y, w, h, fc, z=z, lw=1.2 if z == 1 else 1.0, ls=(0, (4, 2)))

    def label(s, x, y, t):
        w = s.width(t, "", FS) + 0.14
        s.rect(x - w / 2, y - 0.095, w, 0.19, "white", EDGE, ls=(0, (3, 2)))
        s.text(x, y, t)

    def line(s, *p):
        s.a.plot(
            *zip(*p), color=K, lw=1.3, solid_capstyle="butt", solid_joinstyle="miter", zorder=2.5
        )

    def arrow(s, *p):
        (x0, y0), (x1, y1) = p[-2:]
        L, H = 0.1, 0.043
        ux, uy = np.sign(round(x1 - x0, 4)), np.sign(round(y1 - y0, 4))
        s.line(*p[:-1], (x1 - ux * L * 0.8, y1 - uy * L * 0.8))
        s.a.add_patch(
            Polygon(
                [
                    (x1, y1),
                    (x1 - ux * L + uy * H, y1 - uy * L + ux * H),
                    (x1 - ux * L - uy * H, y1 - uy * L - ux * H),
                ],
                fc=K,
                ec="none",
                zorder=4,
            )
        )

    def block(s, x, y0, y1, w=0.15, h=0.14):
        """Draw a downward arrow."""
        m = y1 - h
        s.a.add_patch(
            Polygon(
                [
                    (x - w / 2, y0),
                    (x + w / 2, y0),
                    (x + w / 2, m),
                    (x + w, m),
                    (x, y1),
                    (x - w, m),
                    (x - w / 2, m),
                ],
                fc=HEAD,
                ec=EDGE,
                lw=1.0,
                zorder=4,
                joinstyle="miter",
            )
        )

    def grid(s, x, y, w, items, cols, h=0.235, gx=0.08, gy=0.055):
        """Center the final row and return the bottom edge."""
        bw = (w - gx * (cols - 1)) / cols
        for r in range(0, len(items), cols):
            row = items[r : r + cols]
            x0 = x + (w - len(row) * bw - (len(row) - 1) * gx) / 2
            for k, t in enumerate(row):
                s.box(x0 + k * (bw + gx), y, bw, h, t)
            y += h + gy
        return y - gy


def fig1(D=None):
    F = Flow(6.36)
    X, w, R, v, E = 0.04, 3.82, 4.16, 3.06, 7.22
    # left: survey, screening, background, outcome
    F.head(X, 0.04, w, 0.31, "Online survey in Shanghai")
    F.panel(X, 0.41, w, 0.83)
    F.text(X + w / 2, 0.54, "Distribution channels")
    F.grid(
        X + 0.1, 0.66, w - 0.2, ["WeChat groups", "Community networks", "Social media"], 3, gx=0.06
    )
    F.text(X + w / 2, 1.08, "15 October to 14 November 2025")
    F.arrow((X + w / 2, 1.24), (X + w / 2, 1.46))
    F.panel(X, 1.46, w, 0.86)
    m = X + w / 2
    F.box(X + 0.12, 1.56, 1.05, 0.38, "Returned\n(_n_ = 404)")
    F.box(X + w - 1.17, 1.56, 1.05, 0.38, "Retained\n(_n_ = 361)")
    F.arrow((X + 1.17, 1.75), (X + w - 1.17, 1.75))
    F.text(m, 1.64, "Q29 score of 5")
    F.arrow((m, 1.75), (m, 2.0))
    F.box(m - 1.08, 2.0, 2.16, 0.22, "Excluded, Q29 score of 1 to 4 (_n_ = 43)")
    F.arrow((X + w - 0.12, 1.75), (R, 1.75))
    F.arrow((m, 2.32), (m, 2.54))
    F.panel(X, 2.54, w, 0.83)
    F.text(m, 2.67, "Background and park use")
    F.grid(
        X + 0.1,
        2.79,
        w - 0.2,
        [
            "Gender",
            "Age",
            "Visit frequency",
            "Length of stay",
            "Time of day",
            "Purpose",
            "Company",
            "Distance",
        ],
        4,
        gx=0.06,
        h=0.225,
    )
    F.head(X, 3.43, w, 0.31, "Overall satisfaction (Q11)")
    # right: the 17 rating items
    F.head(R, 0.04, v, 0.31, "Rating items (Q12–Q28)")
    F.panel(R, 0.41, v, 3.33)
    y = 0.54
    for t, q in (
        ("Satisfaction attributes (Q12–Q17)", SAT),
        ("Facilities (Q18–Q25)", FAC),
        ("Perceived impacts (Q26–Q28)", IMP),
    ):
        F.text(R + v / 2, y, t)
        y = F.grid(R + 0.12, y + 0.115, v - 0.24, q, 2) + 0.155
    # analysis and results
    F.block(m, 3.78, 4.04)
    F.block(R + v / 2, 3.78, 4.04)

    def stage(y, h, t):
        F.panel(X, y, E - X, h)
        F.head(X + 0.1, y + 0.1, 1.02, h - 0.2, t)
        F.arrow((X + 1.12, y + h / 2), (X + 1.38, y + h / 2))
        F.panel(X + 1.38, y + 0.08, E - X - 1.46, h - 0.16, INNER, 2)
        return X + 1.48, E - X - 1.66

    x, u = stage(4.07, 1.15, "Statistical\nanalysis")
    F.grid(
        x,
        4.25,
        u,
        [
            "Descriptive statistics",
            "Correlation analysis",
            "Principal component analysis",
            "Exploratory factor analysis",
            "K-means clustering",
            "Regression of Q11 on Q12–Q22 (Figure 2)",
        ],
        2,
        gx=0.12,
    )
    F.block((X + E) / 2, 5.26, 5.52)
    x, u = stage(5.55, 0.76, "Results")
    F.grid(
        x,
        5.73,
        u,
        [
            "Sample profile\n(Figures 3 and 4)",
            "Rating structure\n(Figure 5a–e)",
            "Respondent groups\n(Figure 5f–i)",
            "Agreement with Q11\n(Figures 6 and 7)",
        ],
        4,
        h=0.4,
    )
    return F.fig


def fig2(D=None):
    F = Flow(4.98)

    def panel(X, ttl, top, tr, te, cv, fit, pred, last, loop=False):
        w = 3.3
        c, e = X + 1.15, X + 2.74
        m = X + w / 2
        F.head(X, 0.04, w, 0.31, ttl)
        F.panel(X, 0.41, w, 0.79)
        F.text(m, 0.54, top)
        F.box(X + 0.12, 0.68, 2.06, 0.41, tr)
        F.box(X + 2.3, 0.68, 0.88, 0.41, te)
        F.arrow((c, 1.09), (c, 1.42))
        F.panel(X, 1.42, 2.3, 1.12)
        F.text(c, 1.55, cv)
        F.grid(
            X + 0.1,
            1.68,
            2.1,
            [
                "Linear\nregression",
                "Support vector\nregression",
                "Random\nforest",
                "Gaussian process\nregression",
            ],
            2,
            h=0.355,
        )
        F.arrow((c, 2.54), (c, 2.9))
        F.label(c + 0.7, 2.71, "Lowest mean MAE")
        F.head(X, 2.9, 2.3, 0.43, fit, FS)
        F.arrow((c, 3.33), (c, 3.57))
        F.arrow((e, 1.09), (e, 3.57))
        F.panel(X, 3.57, w, 0.44)
        F.box(X + 0.12, 3.67, w - 0.24, 0.24, pred)
        F.block(m, 4.05, 4.29)
        F.panel(X, 4.32, w, 0.62)
        F.head(X + 0.1, 4.42, 0.8, 0.42, "Results")
        F.arrow((X + 0.9, 4.63), (X + 1.14, 4.63))
        F.box(X + 1.14, 4.42, w - 1.26, 0.42, last)
        if loop:
            q = X - 0.17
            F.arrow((X, 3.79), (q, 3.79), (q, 0.8), (X, 0.8))
            F.a.text(
                q - 0.13,
                2.3,
                "Repeated for five outer folds",
                fontsize=FS,
                family=FAM,
                color=K,
                rotation=90,
                ha="center",
                va="center",
            )

    panel(
        0.04,
        "*a*  Training–holdout split",
        "All respondents (_n_ = 361)",
        "Training set\n(_n_ = 252)",
        "Holdout set\n(_n_ = 109)",
        "Five-fold cross-validation",
        "Selected model refitted\non the training set",
        "Prediction of Q11 for the holdout set",
        "MAE, RMSE and R²",
    )
    panel(
        3.92,
        "*b*  Nested cross-validation",
        "All respondents in five outer folds (_n_ = 361)",
        "Outer training folds\n(_n_ = 288 or 289)",
        "Test fold\n(_n_ = 72 or 73)",
        "Inner five-fold cross-validation",
        "Selected model refitted\non the outer training folds",
        "Prediction of Q11 for the test fold",
        "Mean ± SD of MAE, RMSE\nand R² over five folds",
        True,
    )
    return F.fig
