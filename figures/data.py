"""Plot survey responses and model results (Figures 3–7)."""

import json
import numpy as np, pandas as pd
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples
from matplotlib.ticker import MaxNLocator
from style import *

sat = [
    "Satisfaction_" + s
    for s in ("Access", "Comfort", "Cleanliness", "Safety", "Greenery", "Maintenance")
]
fac = [
    "Facility_" + s
    for s in ("Seating", "Fitness", "Children", "Shade", "WiFi", "Art", "PlantDiversity", "Privacy")
]
imp = ["Impact_Stress", "Impact_Community", "Impact_Quality"]
ITEMS, COLS = SAT + FAC + IMP, sat + fac + imp
FIX = {
    "Seating Facilities": "Seating",
    "Fitness Equipment": "Fitness equipment",
    "Shading Facilities": "Shade",
    "Children's Facilities": "Children’s facilities",
    "Green Quality": "Greenery",
}


def load(R):
    d = pd.read_excel(R / "data" / "survey_data.xlsx")
    T = R / "outputs" / "tables"
    x = d[COLS].to_numpy(float)
    z = (x - x.mean(0)) / x.std(0, ddof=1)
    pca = PCA().fit(z)
    score = pca.transform(z)
    co = pca.components_.copy()
    for k, i in ((0, None), (1, COLS.index("Satisfaction_Maintenance"))):
        if (co[k].sum() if i is None else co[k, i]) < 0:
            co[k] *= -1
            score[:, k] *= -1
    km = KMeans(2, n_init=20, max_iter=500, random_state=42).fit(z)
    q = d.Satisfaction_Overall.groupby(km.labels_).mean()
    lab = np.where(km.labels_ == q.idxmin(), 0, 1)
    sil = silhouette_samples(z, lab, metric="sqeuclidean")
    print(
        "clusters",
        np.bincount(lab),
        "silhouette",
        round(sil.mean(), 4),
        "PC",
        np.round(pca.explained_variance_ratio_[:2] * 100, 1),
    )
    wcss = [
        KMeans(k, n_init=20, max_iter=500, random_state=42).fit(z).inertia_ for k in range(1, 11)
    ]
    pred = pd.read_csv(T / "holdout_predictions.csv")
    return dict(
        d=d,
        T=T,
        n=len(d),
        score=score,
        co=co,
        ratio=pca.explained_variance_ratio_ * 100,
        lab=lab,
        sil=sil,
        wcss=wcss,
        pred=pred,
        obs=pred.observed.to_numpy(),
        gpr=pred.GPR.to_numpy(),
        corr=d[COLS].corr().to_numpy(),
        age=d.Age.value_counts().sort_index().to_numpy(),
        met=pd.read_csv(T / "holdout_metrics.csv").set_index("model"),
        outer=pd.read_csv(T / "nested_cv_folds.csv"),
        cv=pd.read_csv(T / "training_cv.csv"),
    )


def count(d, c, k):
    return d[c].value_counts().reindex(range(1, k + 1), fill_value=0).to_numpy()


C = [
    "#d83b50",
    "#f2ab62",
    "#76a9c6",
    "#34458b",
    "#df9696",
    "#f5d3af",
    "#bfd3de",
    "#a0c49e",
    "#cbc4df",
]
LOOK = {
    "font.family": ["Arial"],
    "font.size": 6.5,
    "axes.titlesize": 7.5,
    "axes.titleweight": "bold",
    "axes.titlepad": 5,
    "axes.labelsize": 7,
    "axes.labelweight": "bold",
    "xtick.labelsize": 6.3,
    "ytick.labelsize": 6.3,
    "axes.linewidth": 0.6,
    "axes.edgecolor": "#333333",
    "axes.unicode_minus": True,
    "axes.spines.top": True,
    "axes.spines.right": True,
    "legend.fontsize": 6,
    "legend.frameon": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
}
CORR = LinearSegmentedColormap.from_list(
    "corr", [C[2], "#c3d9e5", "#ffffff", "#f6cfa6", "#e8836f", C[0]]
)
SL = ["Access", "Comfort", "Clean", "Safety", "Green", "Maintain"]
FL = ["Seating", "Fitness", "Children", "Shade", "WiFi", "Art", "Plant", "Privacy"]
K2 = (C[0], C[2])
FREQ = ["Daily", "3–4/week", "1–2/week", "2–3/month", "≤1/month"]
DUR = ["≤10 min", "11–30 min", "31–60 min", "1–2 h", ">2 h"]
DIST = ["≤5 min", "6–10 min", "11–15 min", "16–20 min", ">20 min"]
SEVENTEEN = SL + FL + ["Stress", "Community", "Quality"]


def figure(rows, cols, h, **k):
    f, a = plt.subplots(rows, cols, figsize=(W, h), layout="constrained", **k)
    f.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.03, hspace=0.05)
    return f, list(np.ravel(a))


def mosaic(h, cols, *cells):
    f = plt.figure(figsize=(W, h), layout="constrained")
    f.get_layout_engine().set(w_pad=0.06, h_pad=0.06, wspace=0.03, hspace=0.05)
    g = f.add_gridspec(max(c[0] for c in cells) + 1, cols)
    return f, [f.add_subplot(g[i, x:y]) for i, x, y in cells]


def finish(f, axes, dx=-24):
    """Set panel borders, grid lines and labels."""
    for a, s in zip(axes, "abcdefghij"):
        if not a.images:
            a.grid(
                True,
                axis=getattr(a, "value_axis", "both"),
                color="#888888",
                alpha=0.2,
                linewidth=0.4,
            )
            a.set_axisbelow(True)
        a.annotate(
            f"({s})",
            (0, 1),
            xycoords="axes fraction",
            xytext=(dx, 5),
            textcoords="offset points",
            fontsize=9,
            fontweight="bold",
            fontfamily="serif",
            annotation_clip=False,
        ).set_in_layout(False)
    return f


def names(a, lb, rot=0):
    a.set_xticks(
        range(len(lb)),
        lb,
        rotation=rot,
        ha="right" if rot else "center",
        rotation_mode="anchor" if rot else None,
    )


def bar(a, v, lb, title, ylabel="Count", rot=0, fmt="%.0f", top=None, color=None):
    b = a.bar(range(len(v)), v, color=color or C[: len(v)], edgecolor="#444444", lw=0.4, alpha=0.88)
    a.value_axis = "y"
    a.tick_params(axis="x", length=0)
    names(a, lb, rot)
    a.set(title=title, ylabel=ylabel, ylim=(0, top or max(v) * 1.16))
    a.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 5, 10]))
    a.bar_label(b, fmt=fmt, padding=1.5, fontsize=6)


def heat(a, m, xl, yl, title, cmap, lo, hi, fmt, rot=40, extend=None, diag=False):
    m = np.array(m, float)
    cmap = plt.get_cmap(cmap).copy()
    cmap.set_bad("#e3e3e3")
    im = a.imshow(
        np.where(np.eye(*m.shape, dtype=bool), np.nan, m) if diag else m,
        aspect="auto",
        cmap=cmap,
        vmin=lo,
        vmax=hi,
    )
    names(a, xl, rot)
    a.set_yticks(range(len(yl)), yl)
    a.set_title(title)
    a.tick_params(length=0)
    for z in range(1, m.shape[1]):
        a.axvline(z - 0.5, color="white", lw=0.7)
    for z in range(1, m.shape[0]):
        a.axhline(z - 0.5, color="white", lw=0.7)
    for (i, j), v in np.ndenumerate(m):
        c = im.cmap(im.norm(v))
        if diag and i == j:
            c = matplotlib.colors.to_rgba("#e3e3e3")
        a.text(
            j,
            i,
            fmt.format(v),
            ha="center",
            va="center",
            fontsize=5.6,
            color="white" if np.dot(c[:3], (0.3, 0.59, 0.11)) < 0.56 else "#222222",
        )
    if extend is None:
        return
    b = a.figure.colorbar(im, ax=a, fraction=0.045, pad=0.025, extend=extend)
    b.ax.tick_params(labelsize=5.8, length=2)
    b.outline.set_linewidth(0.5)


def tint(c):
    return LinearSegmentedColormap.from_list("t", ["white", c])


def fig3(D):
    d = D["d"]
    n = D["n"]
    f, a = mosaic(
        6.7,
        12,
        (0, 0, 3),
        (0, 3, 6),
        (0, 6, 9),
        (0, 9, 12),
        (1, 0, 4),
        (1, 4, 8),
        (1, 8, 12),
        (2, 0, 4),
        (2, 4, 8),
        (2, 8, 12),
    )
    bar(a[0], count(d, "Gender", 3), ["Male", "Female", "Other*"], "Gender")
    bar(a[1], count(d, "Age", 6), AGES, "Age", rot=45)
    bar(a[2], count(d, "Frequency", 5), FREQ, "Visit Frequency", rot=45)
    bar(a[3], count(d, "Duration", 5), DUR, "Stay Duration", rot=45)
    d, n = D["d"], D["n"]
    share = lambda p, k: d[[p + s for s in k]].sum().to_numpy() / n * 100
    pk = ["Relax", "Exercise", "Walk", "Social", "Commute", "Study", "View", "Work", "Other"]
    pl = [
        "Relax",
        "Exercise",
        "Dog/child walk",
        "Social",
        "Commute",
        "Study",
        "View",
        "Phone/work",
        "Other",
    ]
    ck = ["Alone", "Partner", "Children", "Parents", "Friends", "Colleagues", "Pets"]
    bar(
        a[4],
        share("Time_", ("Morning", "AM", "Noon", "PM", "Evening", "Night", "Late")),
        ["06–09", "09–12", "12–14", "14–18", "18–20", "20–22", "After 22"],
        "Usage Time Periods",
        "Respondents (%)",
        45,
        "%.1f",
    )
    bar(a[5], share("Purpose_", pk), pl, "Purpose Distribution", "Respondents (%)", 45, "%.1f")
    bar(a[6], share("Companion_", ck), ck, "Companion Distribution", "Respondents (%)", 45, "%.1f")
    for x, c, lb, t, col in (
        (a[7], "Frequency", FREQ, "Distance–Frequency Counts", C[2]),
        (a[8], "Duration", DUR, "Distance–Duration Counts", C[1]),
    ):
        m = pd.crosstab(d.Distance, d[c]).reindex(
            index=range(1, 6), columns=range(1, 6), fill_value=0
        )
        heat(x, m, lb, DIST, t, tint(col), 0, 75, "{:.0f}")
        x.set(
            xlabel="Visit Frequency" if c == "Frequency" else "Stay Duration",
            ylabel="Walking Time from Home" if c == "Frequency" else None,
        )
    m = d.groupby("Age")[["Purpose_" + s for s in pk[:5]]].sum()
    heat(a[9], m, pl[:5], AGES, "Age–Purpose Counts", tint(C[3]), 0, m.to_numpy().max(), "{:.0f}")
    a[9].set(xlabel="Purpose", ylabel="Age Group")
    return finish(f, a)


def fig4(D):
    d = D["d"]
    f, a = mosaic(
        6.7,
        6,
        (0, 0, 2),
        (0, 2, 4),
        (0, 4, 6),
        (1, 0, 4),
        (1, 4, 6),
        (2, 0, 2),
        (2, 2, 4),
        (2, 4, 6),
    )
    bar(a[0], count(d, "Satisfaction_Overall", 5), list("12345"), "Overall Satisfaction", top=215)
    a[0].set_xlabel("Rating")
    bar(a[1], d[sat].mean().to_numpy(), SL, "Satisfaction Attributes", "Mean Rating", 40, "%.2f", 5)
    q = ["Overall"] + SL
    heat(
        a[2],
        d[["Satisfaction_Overall"] + sat].corr(),
        q,
        q,
        "Satisfaction Correlations",
        CORR,
        0.35,
        0.75,
        "{:.2f}",
        diag=True,
    )
    bar(a[3], d[fac].mean().to_numpy(), FL, "Facility Ratings", "Mean Rating", 0, "%.2f", 5)
    bar(
        a[4],
        d[imp].mean().to_numpy(),
        ["Stress\nrelief", "Community\ninteraction", "Community\nquality"],
        "Perceived Impacts",
        "Mean Rating",
        0,
        "%.2f",
        5,
    )
    d = D["d"]
    oc = ["Age", "Distance", "Frequency", "Duration"]
    heat(
        a[5],
        d[sat + fac].corr().loc[sat, fac],
        FL,
        SL,
        "Attribute–Facility Correlations",
        CORR,
        0.35,
        0.75,
        "{:.2f}",
    )
    r = [stats.spearmanr(d[c], d.Satisfaction_Overall).statistic for c in oc]
    a[6].bar(range(4), r, color=C[:4], edgecolor="#444444", lw=0.4, alpha=0.88)
    a[6].axhline(0, color="#444444", lw=0.6)
    names(a[6], oc, 40)
    a[6].value_axis = "y"
    a[6].tick_params(axis="x", length=0)
    for i, v in enumerate(r):
        a[6].text(
            i,
            v + (0.003 if v > 0 else -0.003),
            f"{v:.3f}".replace("-", "−"),
            ha="center",
            va="bottom" if v > 0 else "top",
            fontsize=6,
        )
    a[6].set(title="Background Variables", ylabel="Spearman correlation", ylim=(-0.10, 0.10))
    a[6].set_yticks([-0.1, -0.05, 0, 0.05, 0.1])
    heat(
        a[7],
        d[fac].corr(),
        FL,
        FL,
        "Facility Correlations",
        CORR,
        0.35,
        0.75,
        "{:.2f}",
        extend="neither",
        diag=True,
    )
    return finish(f, a)


def fig5(D):
    d, r, s, co = D["d"], D["ratio"], D["score"], D["co"]
    cu = np.cumsum(r)
    k = np.arange(1, 11)
    f, a = mosaic(6.7, 3, *[(i, j, j + 1) for i in range(3) for j in range(3)])
    a[0].plot(k, cu[:10], "o-", color=C[2], mec="#456d85", lw=1.5, ms=4)
    a[0].axhline(80, color="#777777", ls="--", lw=0.9)
    a[0].annotate(
        f"PC8: {cu[7]:.1f}%",
        (8, cu[7]),
        (5.4, 85),
        arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6),
        fontsize=6.3,
    )
    a[0].set(
        xlabel="Number of Components",
        ylabel="Cumulative Variance (%)",
        title="Cumulative Variance",
        xticks=k,
        ylim=(50, 90),
    )
    o = d.Satisfaction_Overall.to_numpy()
    rc = [C[0], C[1], "#c9c9c9", C[2], C[3]]
    for v in (4, 3, 5, 2, 1):
        a[1].scatter(s[o == v, 0], s[o == v, 1], s=9, color=rc[v - 1], alpha=0.8, lw=0)
    a[1].set_ylim(-3.8, 8.4)
    a[1].legend(
        handles=[
            plt.Line2D([], [], ls="", marker="o", ms=3.4, color=c, label=str(k + 1))
            for k, c in enumerate(rc)
        ],
        title="Overall rating",
        title_fontsize=6,
        loc="upper right",
        ncol=5,
        handletextpad=0,
        columnspacing=0.5,
        borderaxespad=0.2,
    )
    a[1].set(xlabel=f"PC1 ({r[0]:.1f}%)", ylabel=f"PC2 ({r[1]:.1f}%)", title="PC1–PC2 Scores")
    i = np.arange(17)
    for j, c in ((0, C[3]), (1, C[4])):
        a[2].bar(
            i + (j - 0.5) * 0.38,
            co[j],
            width=0.38,
            color=c,
            edgecolor="#333333",
            lw=0.3,
            label=f"PC{j + 1}",
        )
    a[2].axhline(0, color="#333333", lw=0.6)
    a[2].value_axis = "y"
    names(a[2], SEVENTEEN, 55)
    a[2].set(ylabel="Eigenvector Coefficient", title="PC1–PC2 Coefficients", ylim=(-0.45, 0.68))
    a[2].legend(loc="upper right", ncol=2)
    A = pd.read_csv(D["T"] / "R3_C6_parallel_analysis.csv")
    L = pd.read_csv(D["T"] / "R3_C6_single_factor_loadings.csv")
    a[3].plot(A.component, A.observed, "o-", color=C[0], lw=1.4, ms=3, label="Observed")
    a[3].plot(
        A.component,
        A.permutation_p95,
        "s--",
        color=C[1],
        lw=1.2,
        ms=2.4,
        label="Permutation\n95th percentile",
    )
    a[3].set(
        xlabel="Ordered Component",
        ylabel="Eigenvalue",
        title="Parallel Analysis",
        xticks=[1, 5, 9, 13, 17],
    )
    a[3].legend(loc="upper right")
    b = a[4].barh(
        range(17), L.ML_loading, height=0.72, color=C[2], edgecolor="#444444", lw=0.4, alpha=0.9
    )
    a[4].bar_label(b, fmt="%.2f", padding=1.5, fontsize=5.6)
    a[4].value_axis = "x"
    a[4].set_yticks(range(17), SEVENTEEN)
    a[4].tick_params(axis="y", length=0)
    a[4].set(
        ylim=(16.6, -0.6),
        xlim=(0, 1),
        xlabel="Standardized ML Loading",
        title="One-Factor Loadings",
    )
    d, lab, s, sil = D["d"], D["lab"], D["score"], D["sil"]
    t = ["Cluster 1\n(Low)", "Cluster 2\n(High)"]
    a[5].plot(range(1, 11), D["wcss"], "o-", color=C[0], mec="#8f1f31", lw=1.5, ms=4)
    a[5].set(
        xlabel="Number of Clusters (k)",
        ylabel="Within-Cluster Sum of Squares",
        title="Elbow Method",
        xticks=range(2, 11, 2),
        yticks=range(2000, 6001, 1000),
        ylim=(1900, 6500),
    )
    x = 0
    for c in (0, 1):
        v = np.sort(sil[lab == c])[::-1]
        a[6].fill_between(np.arange(len(v)) + x, v, step="mid", color=K2[c], lw=0, alpha=0.88)
        a[6].text(
            x + len(v) / 2, 0.12, f"Cluster {c + 1}\nmean {v.mean():.2f}", ha="center", fontsize=6
        )
        x += len(v) + 8
    a[6].axhline(sil.mean(), color="black", ls="--", lw=0.9)
    a[6].text(x - 8, 0.82, f"Overall mean {sil.mean():.3f}", ha="right", va="center", fontsize=6)
    a[6].set(
        xlabel="Respondents, sorted within cluster",
        ylabel="Silhouette Value",
        title="Silhouette Plot",
        xlim=(-4, x - 4),
        ylim=(min(-0.02, sil.min() - 0.02), 0.88),
    )
    for c, q in ((0, "Cluster 1 (Low)"), (1, "Cluster 2 (High)")):
        m = lab == c
        a[7].scatter(
            s[m, 0],
            s[m, 1],
            s=9,
            color=K2[c],
            alpha=0.75,
            ec="#7a3a40" if c == 0 else "#456d85",
            lw=0.2,
            label=q,
        )
    g = np.array([s[lab == c, :2].mean(0) for c in (0, 1)])
    a[7].scatter(g[:, 0], g[:, 1], s=34, color="black", marker="X", lw=0, label="Centroids")
    a[7].set(
        xlabel=f"PC1 ({D['ratio'][0]:.1f}%)",
        ylabel=f"PC2 ({D['ratio'][1]:.1f}%)",
        title="Clusters in PCA Space",
        ylim=(-3.8, 8.4),
    )
    a[7].legend(loc="upper right", handletextpad=0.2, borderaxespad=0.2)
    for c, lb in ((0, "Cluster 1 (Low)"), (1, "Cluster 2 (High)")):
        a[8].bar(
            np.arange(6) + (c - 0.5) * 0.38,
            [d.loc[lab == c, q].mean() for q in sat],
            width=0.38,
            color=K2[c],
            edgecolor="#444444",
            lw=0.4,
            alpha=0.88,
            label=lb,
        )
    a[8].value_axis = "y"
    a[8].tick_params(axis="x", length=0)
    names(a[8], SL, 45)
    a[8].set(ylabel="Mean Rating", title="Cluster Satisfaction Profiles", ylim=(0, 5.9))
    a[8].set_yticks(range(6))
    a[8].legend(
        loc="upper center",
        ncol=2,
        handlelength=1,
        columnspacing=1,
        handletextpad=0.4,
        borderaxespad=0.3,
    )
    return finish(f, a, -21)


FULL = [
    "Accessibility",
    "Comfort",
    "Cleanliness",
    "Safety",
    "Green Quality",
    "Maintenance",
    "Seating Facilities",
    "Fitness Equipment",
    "Children's Facilities",
    "Shading Facilities",
    "WiFi",
]
EL = SL + FL[:5]
MN, MS, MC = (
    ["Linear regression", "SVR", "Random forest", "GPR"],
    ["Linear\nregression", "SVR", "Random\nforest", "GPR"],
    C[:4],
)


def agree(a, o, p, c, title):
    a.plot([0.5, 5.6], [0.5, 5.6], "k--", lw=1, zorder=1)
    a.scatter(
        o + swarm(p, width=0.3, step=0.05),
        p,
        s=11,
        color=c,
        alpha=0.8,
        ec="#555555",
        lw=0.3,
        zorder=3,
    )
    a.set(
        xlim=(0.5, 5.6),
        ylim=(0.5, 5.6),
        xticks=range(1, 6),
        yticks=range(1, 6),
        xlabel="Actual Satisfaction",
        ylabel="Predicted Satisfaction",
        title=title,
    )


def fig6(D):
    t = pd.read_csv(D["T"] / "table2_corrected.csv").set_index("variable").loc[FULL]
    p = D["pred"]["Linear regression"].to_numpy()
    e = D["obs"] - p
    f, a = mosaic(4.5, 3, (0, 0, 3), (1, 0, 1), (1, 1, 2), (1, 2, 3))
    a[0].value_axis = "y"
    a[0].tick_params(axis="x", length=0)
    b = a[0].bar(
        range(11),
        t.coefficient,
        color=[
            C[0] if v < 0.001 else C[1] if v < 0.01 else C[2] if v < 0.05 else "#cfcfcf"
            for v in t.p
        ],
        edgecolor="#333333",
        lw=0.4,
        alpha=0.92,
    )
    a[0].bar_label(b, fmt="%.3f", padding=1.5, fontsize=5.8)
    names(a[0], EL)
    a[0].set(
        yticks=[0, 0.05, 0.1, 0.15, 0.2],
        ylabel="Coefficient (points per 1 SD)",
        title="Regression Coefficients",
        ylim=(0, 0.2),
    )
    a[0].legend(
        handles=[
            Rectangle((0, 0), 1, 1, fc=c, ec="#333333", lw=0.4, label=q)
            for c, q in (
                (C[0], "$p$ < 0.001"),
                (C[1], "$p$ < 0.01"),
                (C[2], "$p$ < 0.05"),
                ("#cfcfcf", "$p$ ≥ 0.05"),
            )
        ],
        loc="upper center",
        ncol=4,
        handlelength=1,
        columnspacing=1,
        handletextpad=0.4,
    )
    agree(a[1], D["obs"], p, C[2], "Predicted vs Actual (Holdout)")
    a[2].scatter(p, e, s=13, color=C[2], alpha=0.65, ec="#456d85", lw=0.3)
    a[2].axhline(0, color="black", ls="--", lw=1)
    a[2].set(
        xlabel="Predicted Value",
        ylabel="Residual",
        title="Residual Plot",
        xlim=(0.5, 5.6),
        ylim=(-1, 1),
        yticks=[-1, -0.5, 0, 0.5, 1],
    )
    (x, y), (m, b, _) = stats.probplot(e)
    a[3].plot(x, b + m * x, "--", color=C[1], lw=1.3)
    a[3].scatter(x, y, s=11, color="#4c4c4c", lw=0, alpha=0.8, zorder=3)
    a[3].set(
        xlabel="Theoretical Quantiles",
        ylabel="Sample Quantiles",
        title="Residual Q–Q Plot",
        xlim=(-3, 3),
        ylim=(-1, 1),
        yticks=[-1, -0.5, 0, 0.5, 1],
    )
    return finish(f, a)


NEST = (
    ("Six-attribute mean", "Six-attribute mean", C[1], "s", "--"),
    ("Linear regression", "Linear regression", C[0], "o", "-"),
    ("Nested selected procedure", "Nested selection", C[3], "D", ":"),
)


def folds(a, D, ylabel, title):
    for k, q, c, m, l in NEST:
        v = D["outer"][D["outer"].model == k].sort_values("fold")
        a.plot(v.fold, v.MAE, marker=m, color=c, ls=l, lw=1.4, ms=3.6, label=q)
    a.set(
        xlabel="Outer Validation Fold",
        ylabel=ylabel,
        title=title,
        xticks=range(1, 6),
        ylim=(0.1, 0.32),
        yticks=[0.1, 0.15, 0.2, 0.25, 0.3],
    )
    a.legend(loc="upper left", borderaxespad=0.3)


def fig7(D):
    M = D["met"]
    f, a = mosaic(
        6.7,
        6,
        (0, 0, 2),
        (0, 2, 4),
        (0, 4, 6),
        (1, 0, 2),
        (1, 2, 4),
        (1, 4, 6),
        (2, 0, 3),
        (2, 3, 6),
    )
    for x, k, t, top in (
        (a[0], "MAE", "Mean Absolute Error (Holdout)", 0.3),
        (a[1], "RMSE", "Root Mean Square Error (Holdout)", 0.6),
        (a[2], "R2", "Predictive R² (Holdout)", 1.25),
    ):
        bar(x, M.loc[MN, k].to_numpy(), MS, t, "R²" if k == "R2" else k, 0, "%.3f", top)
        x.axhline(
            M.loc["Six-attribute mean", k],
            color="#555555",
            ls="--",
            lw=0.8,
            label="Six-attribute mean",
            zorder=0.9,
        )
        if k == "MAE":
            x.legend(loc="upper right", borderaxespad=0.3)
    folds(a[3], D, "Outer-fold MAE", "Nested Cross-Validation")
    cv = D["cv"]
    b = a[4].boxplot(
        [cv[cv.model == m].MAE for m in MN],
        patch_artist=True,
        widths=0.55,
        medianprops=dict(color="#222222", lw=1.2),
        whiskerprops=dict(lw=0.7),
        capprops=dict(lw=0.7),
        boxprops=dict(lw=0.6),
        positions=range(4),
    )
    for q, c in zip(b["boxes"], MC):
        q.set(facecolor=c, alpha=0.75)
    names(a[4], MS)
    a[4].value_axis = "y"
    a[4].set(ylabel="CV MAE (Training Set)", title="5-Fold Cross-Validation MAE")
    v = (
        pd.read_csv(D["T"] / "rf_importance_verified.csv")
        .set_index("feature")
        .loc[FULL]
        .relative_importance.to_numpy()
    )
    bar(
        a[5],
        v,
        EL,
        "Random Forest Importance",
        "Relative Importance",
        45,
        "%.2f",
        color=[C[3] if q == v.max() else C[2] for q in v],
    )
    agree(a[6], D["obs"], D["gpr"], C[2], "GPR Holdout Predictions")
    ks = ["MAE", "RMSE", "R2"]
    B = pd.read_csv(D["T"] / "paired_bootstrap.csv")[ks]
    J = json.loads((D["T"] / "verified_results.json").read_text())["bootstrap_CI"]
    p = D["met"].loc["GPR", ks].to_numpy(float)
    lo, hi = np.array([J[k] for k in ks], float).T
    for i, k in enumerate(ks):
        a[7].plot(
            [i, i],
            B[k].quantile([0.25, 0.75]),
            color=C[4],
            lw=8,
            solid_capstyle="butt",
            label="Bootstrap IQR" if i == 0 else None,
            zorder=2,
        )
    a[7].errorbar(
        range(3),
        p,
        yerr=[p - lo, hi - p],
        fmt="o",
        color="#3d7fa6",
        lw=1.3,
        ms=4.5,
        capsize=4,
        label="Point estimate and 95% CI",
        zorder=3,
    )
    a[7].set(
        ylabel="Metric Value",
        title="Conditional Bootstrap 95% CI and IQR",
        xlim=(-0.5, 2.5),
        ylim=(0, 1.2),
    )
    a[7].set_xticks(range(3), ["MAE", "RMSE", "R²"])
    a[7].legend(loc="upper left")
    return finish(f, a)


def look(fn):
    def g(D):
        with plt.rc_context(LOOK):
            f = fn(D)
            f.canvas.draw()
            return f

    return g


for _n in range(3, 8):
    globals()[f"fig{_n}"] = look(globals()[f"fig{_n}"])
