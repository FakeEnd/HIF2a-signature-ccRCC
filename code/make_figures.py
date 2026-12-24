#!/usr/bin/env python3
"""Nature-style figures for the HIF269 manuscript, drawn as vector graphics from source_data/.

Every data panel is plotted from a file in ../source_data/ that is produced by the scripts in
code/analysis/ from the public datasets (see code/download_data.sh). Figs 1a,b and 7a-c are
schematics; Fig. 7d,e is computed analytically.

Run:  python make_figures.py          (needs matplotlib, numpy, pandas)

By default this writes the Nature-style set (lower-case panel labels) to ../figures/. For the
Cancers (MDPI) submission, with capital panel labels, MDPI file names and 600 d.p.i. TIFF copies:

      python make_figures.py --journal cancers      (also needs pillow; writes ../figures_cancers/)
"""
import argparse
import math
import os
from statistics import NormalDist

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker  # noqa: F401
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT = os.path.join(ROOT, "figures")
SRC = os.path.join(ROOT, "source_data")
os.makedirs(OUT, exist_ok=True)

# House style: Arial, 5-7 pt text, 8 pt bold lower-case panel labels, 0.5 pt axes,
# 183 mm wide, fonts embedded as TrueType.
mpl.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.tt": "Arial:italic",   # \mathtt: fully italic gene symbols
    "font.size": 7, "axes.labelsize": 7, "axes.titlesize": 7, "xtick.labelsize": 6, "ytick.labelsize": 6,
    "legend.fontsize": 6, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2.5, "lines.linewidth": 0.75,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    "savefig.dpi": 600, "figure.dpi": 150,
})

MM = 1 / 25.4
NAVY, TEAL, RUST, PURPLE = "#245785", "#187d76", "#ad5636", "#856f9c"
GRID, LIGHT, GREY, LINE = "#d5e0e5", "#bed0dc", "#6b7780", "#aab4ba"
LINEAGE = {"Tumour": "#3474a0", "Immune": "#d38954", "Endothelial": "#5f9788", "Mural": "#856f9c",
           "Unassigned": "#c9d0d2"}
COHORT_COL = {"JAVELIN": NAVY, "IMmotion150": TEAL, "Beuselinck": RUST}
COHORT_NAME = {"JAVELIN": "JAVELIN Renal 101", "IMmotion150": "IMmotion150", "Beuselinck": "Beuselinck"}
CLASS_COL = {"VEGFR TKI": NAVY, "PD-(L)1 combination": TEAL, "PD-(L)1 alone": PURPLE, "mTOR inhibitor": RUST}
TERTILE_COL = {"Low": "#9dbbd6", "Middle": "#4f82b3", "High": "#173d66"}
MKI67, EPAS1 = r"$\mathtt{MKI67}$", r"$\mathtt{EPAS1}$"
RHO, MINUS = "ρ", "−"
N01 = NormalDist()
DASH = (0, (3, 2))


def read(name):
    return pd.read_csv(os.path.join(SRC, name))


def new_fig(w, h):
    fig = plt.figure(figsize=(w * MM, h * MM))
    fig._w, fig._h = w, h
    return fig


def add_ax(fig, x, y, w, h, **kw):
    """Axes placed in millimetres measured from the top-left corner."""
    return fig.add_axes([x / fig._w, 1 - (y + h) / fig._h, w / fig._w, h / fig._h], **kw)


def canvas(fig):
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, fig._w)
    ax.set_ylim(fig._h, 0)
    ax.axis("off")
    return ax


# Journal-specific settings, changed by --journal (see the end of this file).
PANEL_UPPER = False   # True: panels are labelled A, B, C (MDPI); False: a, b, c (Nature)
FILE_NAMES = {}       # default file stem -> stem to write, e.g. ExtendedData_Fig1 -> Figure_S1
WRITE_TIFF = False    # also write an RGB, LZW-compressed TIFF at 600 d.p.i.


def pl(letters):
    """Panel letter(s) in the case used by the target journal, for labels and cross-references."""
    return letters.upper() if PANEL_UPPER else letters


def label(fig, x, y, letter):
    fig.text(x / fig._w, 1 - y / fig._h, pl(letter), fontsize=8, fontweight="bold", ha="left", va="top")


def title(fig, x, y, text):
    fig.text(x / fig._w, 1 - y / fig._h, text, fontsize=7, ha="left", va="top")


def save(fig, name):
    name = FILE_NAMES.get(name, name)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    if WRITE_TIFF:
        from PIL import Image
        Image.MAX_IMAGE_PIXELS = None
        with Image.open(os.path.join(OUT, f"{name}.png")) as im:
            rgba = im.convert("RGBA")
            flat = Image.new("RGB", rgba.size, "white")
            flat.paste(rgba, mask=rgba.split()[3])
            flat.save(os.path.join(OUT, f"{name}.tif"), compression="tiff_lzw", dpi=(600, 600))
    print("wrote", name)


def num(v, nd):
    return f"{v:.{nd}f}".replace("-", MINUS)


def hgrid(ax, values):
    for v in values:
        ax.axhline(v, color=GRID, lw=0.5, zorder=0)


def vgrid(ax, values):
    for v in values:
        ax.axvline(v, color=GRID, lw=0.5, zorder=0)


def forest_point(ax, y, hr, lo, hi, colour, marker="o", ms=3.6, xmax=None, cap=0.12, lw=1.0):
    """Estimate with interval; an interval that leaves the axis is clipped and ends in an arrow."""
    hi_c = hi if xmax is None or hi <= xmax else xmax
    ax.plot([lo, hi_c], [y, y], color=colour, lw=lw, solid_capstyle="butt", zorder=2)
    ax.plot([lo, lo], [y - cap, y + cap], color=colour, lw=lw, zorder=2)
    if hi_c == hi:
        ax.plot([hi, hi], [y - cap, y + cap], color=colour, lw=lw, zorder=2)
    else:
        ax.plot(hi_c, y, marker=">", color=colour, ms=2.6, zorder=2, clip_on=False)
    ax.plot(hr, y, marker, color=colour, ms=ms, zorder=3)


def hr_axis(ax, lo=0.2, hi=4.6, ticks=(0.25, 0.5, 1, 2, 4)):
    vgrid(ax, [t for t in ticks if t != 1])
    ax.axvline(1, color="black", lw=0.5, ls=DASH, zorder=1)
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_locator(mpl.ticker.NullLocator())
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)


def km_panel(ax, curves, summary, trial, arm, xmax, legend=True):
    c = curves[(curves.trial == trial) & (curves.arm == arm)]
    s = summary[(summary.trial == trial) & (summary.arm == arm)].set_index("tertile")
    hgrid(ax, [0.25, 0.5, 0.75])
    for t in ("Low", "Middle", "High"):
        d = c[c.tertile == t]
        ax.step(d.months, d.pfs, where="post", color=TERTILE_COL[t], lw=1.0,
                label=f"{t} ($\\mathit{{n}}$ = {int(s.loc[t, 'patients'])})")
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 1.02)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0", "0.25", "0.50", "0.75", "1.00"])
    ax.set_xticks(np.arange(0, xmax + 1, 6))
    ax.set_xlabel("Months")
    ax.set_ylabel("PFS probability")
    if legend:
        ax.legend(frameon=False, loc="upper right", handlelength=1.4, borderaxespad=0.1, labelspacing=0.25,
                  title="HIF269 third", title_fontsize=6)


# ----------------------------------------------------------------------------- Fig. 1
def fig1():
    W, H = 183, 120
    fig = new_fig(W, H)
    cv = canvas(fig)
    label(fig, 1, 1.5, "a")
    stages = [(NAVY, "PT2399 in tumourgrafts", "Drug versus vehicle defines genes\ndownregulated by HIF-2 inhibition"),
              (TEAL, "PT2385 in patients", "Paired biopsies: pharmacodynamic\nreference for the same gene set"),
              (RUST, "Belzutifan in patients", "Does the pretreatment score relate\nto PFS? Not yet testable")]
    x0, bw, bh, gap = 5, 46, 13.5, 4
    for i, (col, head, body) in enumerate(stages):
        y = 6 + i * (bh + gap)
        cv.add_patch(FancyBboxPatch((x0, y), bw, bh, boxstyle="round,pad=0,rounding_size=1.2", fc="white", ec=col, lw=0.75))
        cv.add_patch(Rectangle((x0, y), 1.6, bh, fc=col, ec="none"))
        cv.text(x0 + 3.6, y + 2.0, head, fontsize=7, fontweight="bold", va="top", color=col)
        cv.text(x0 + 3.6, y + 5.7, body, fontsize=6, va="top", linespacing=1.25)
        if i < 2:
            cv.add_patch(FancyArrowPatch((x0 + bw / 2, y + bh + 0.3), (x0 + bw / 2, y + bh + gap - 0.3),
                                         arrowstyle="-|>", mutation_scale=5, lw=0.6, color="black"))
    label(fig, 55, 1.5, "b")
    gm = read("SupplementaryData1_gene_mapping.csv")
    n_bg = sum(1 for _ in open(os.path.join(SRC, "SupplementaryData1_background_genes.txt")))
    steps = [(str(len(gm)), "entries in the\nsource table"),
             (str(gm["approved_symbol"].nunique()), "unique approved\ngene symbols"),
             (str(gm.loc[gm["member_of_HIF269"], "approved_symbol"].nunique()), "genes covered in all\nfour expression\nresources")]
    bx, bw2 = 59, 38
    for i, (n, txt) in enumerate(steps):
        y = 6 + i * (bh + gap)
        cv.add_patch(FancyBboxPatch((bx, y), bw2, bh, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc="#eef3f6" if i < 2 else "#dfeaf1", ec=NAVY, lw=0.6))
        cv.text(bx + 2.5, y + bh / 2, n, fontsize=12, fontweight="bold", color=NAVY, va="center")
        cv.text(bx + 14, y + bh / 2, txt, fontsize=6, va="center", linespacing=1.2)
        if i < 2:
            cv.add_patch(FancyArrowPatch((bx + bw2 / 2, y + bh + 0.3), (bx + bw2 / 2, y + bh + gap - 0.3),
                                         arrowstyle="-|>", mutation_scale=5, lw=0.6, color="black"))
    cv.text(bx + bw2 / 2 + 1.8, 6 + bh + gap / 2, "1 alias merged", fontsize=5.5, va="center", color=GREY)
    cv.text(bx + bw2 / 2 + 1.8, 6 + 2 * bh + 1.5 * gap, f"7 excluded ({pl('c')})", fontsize=5.5, va="center", color=GREY)
    cv.text(bx, 6 + 3 * bh + 2 * gap + 1.4, f"Fixed ranking background: {n_bg:,} genes", fontsize=6, va="top")

    label(fig, 103, 1.5, "c")
    title(fig, 108, 2.0, "Coverage of the seven excluded genes")
    cov = read("Fig1c_gene_coverage.csv").set_index("gene")
    res = ["JAVELIN", "IMmotion150", "Beuselinck", "CheckMate"]
    ax = add_ax(fig, 126, 9, 34, 33)
    for i, g in enumerate(cov.index):
        for j, r in enumerate(res):
            ok = bool(cov.loc[g, r])
            ax.scatter(j, i, s=24, marker="o", fc=TEAL if ok else "white", ec=TEAL if ok else GREY, lw=0.6, zorder=3)
    ax.set_xlim(-0.6, 3.6)
    ax.set_ylim(len(cov) - 0.4, -0.6)
    ax.set_xticks(range(4))
    ax.set_xticklabels(res, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(cov)))
    ax.set_yticklabels(cov.index, style="italic")
    for s in ("left", "bottom"):
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0)
    ax.legend(handles=[Line2D([], [], marker="o", ls="", mfc=TEAL, mec=TEAL, ms=4.5, label="Covered"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=GREY, ms=4.5, label="Absent")],
              loc="center left", bbox_to_anchor=(1.02, 0.5), frameon=False, handletextpad=0.2, borderaxespad=0)

    # d, all treatment arms with linked score and PFS
    y0 = 68
    label(fig, 1, y0 - 6.5, "d")
    title(fig, 6, y0 - 6.0, "Treatment arms with a linked score and PFS")
    arms = read("Fig1d_treatment_arms.csv")
    ax = add_ax(fig, 62, y0, 78, 42)
    for i, r in arms.iterrows():
        col = CLASS_COL[r.drug_class]
        ax.barh(i, r.pfs_events, 0.68, color=col)
        ax.barh(i, r.censored, 0.68, left=r.pfs_events, color=col, alpha=0.3)
        ax.text(r.patients + 6, i, f"{int(r.pfs_events)}/{int(r.patients)}", va="center", fontsize=5.5)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([f"{r.arm}  ·  {r.trial}" for _, r in arms.iterrows()])
    ax.set_ylim(len(arms) - 0.4, -0.6)
    ax.set_xlim(0, 430)
    ax.set_xlabel("Patients")
    ax.tick_params(axis="y", length=0)
    handles = [Rectangle((0, 0), 1, 1, fc=c, label=k) for k, c in CLASS_COL.items()]
    handles += [Rectangle((0, 0), 1, 1, fc=GREY, label="PFS event"), Rectangle((0, 0), 1, 1, fc=GREY, alpha=0.3, label="Censored")]
    ax.legend(handles=handles, loc="center left", bbox_to_anchor=(1.04, 0.5), frameon=False, handlelength=0.9,
              handleheight=0.8, handletextpad=0.4, borderaxespad=0, labelspacing=0.45)
    save(fig, "Fig1")


# ----------------------------------------------------------------------------- Fig. 2
def fig2():
    sc = read("Fig2abc_Fig6b_patient_scores.csv")
    cor = read("Fig2d_spearman_correlations.csv").set_index("cohort")
    W, pw, ph = 183, 43, 27
    xs, ys = [15, 76, 137], [8, 8 + 27 + 20]
    fig = new_fig(W, ys[1] + ph + 19)
    for letter, cohort, x in (("a", "JAVELIN", xs[0]), ("b", "IMmotion150", xs[1]), ("c", "Beuselinck", xs[2])):
        d = sc[sc.cohort == cohort]
        ax = add_ax(fig, x, ys[0], pw, ph)
        hgrid(ax, range(-3, 5))
        vgrid(ax, [0.2, 0.4, 0.6, 0.8, 1.0])
        ax.scatter(d.mki67_percentile, d.hif269_reference_sd, s=4.5, color=COHORT_COL[cohort], alpha=0.7, lw=0, zorder=2)
        ax.set_xlim(0.03, 1.02)
        ax.set_ylim(-3.5, 4.1)
        ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticks(range(-3, 5))
        ax.set_yticklabels([num(v, 0) for v in range(-3, 5)])
        ax.set_xlabel(f"{MKI67} expression percentile")
        ax.set_ylabel("HIF269 score (reference s.d.)")
        ax.text(0.04, 0.95, f"$\\mathit{{n}}$ = {len(d)}    {RHO} = {cor.loc[cohort, 'MKI67']:.2f}", transform=ax.transAxes,
                fontsize=6, va="top", bbox=dict(fc="white", ec="none", pad=0.6))
        label(fig, x - 14, ys[0] - 7, letter)
        title(fig, x, ys[0] - 5.6, COHORT_NAME[cohort])

    rows = [(MKI67, "MKI67"), ("P5 index", "P5"), ("T-effector", "T_effector"), ("Angiogenesis", "Angiogenesis"), (EPAS1, "EPAS1")]
    cols = ["JAVELIN", "IMmotion150", "Beuselinck"]
    mat = np.array([[cor.loc[c, k] for c in cols] for _, k in rows])
    x, y = xs[0], ys[1]
    label(fig, x - 14, y - 7, "d")
    title(fig, x, y - 5.6, f"Spearman {RHO} with HIF269")
    ax = add_ax(fig, x + 4, y, 34, ph)
    im = ax.imshow(mat, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, num(mat[i, j], 2), ha="center", va="center", fontsize=6,
                    color="white" if abs(mat[i, j]) > 0.6 else "black")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["JAVELIN", "IMmotion", "Beuselinck"], fontsize=5.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cax = add_ax(fig, x + 39.5, y + 2, 1.6, ph - 4)
    cb = fig.colorbar(im, cax=cax, ticks=[-1, 0, 1])
    cb.ax.set_yticklabels([f"{MINUS}1", "0", "1"])
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, width=0.4)

    # e, per-gene correlation with MKI67: members against the background
    g = read("Fig2e_gene_correlations_with_MKI67.csv")
    mem = g[g.member & (g.gene != "MKI67")]
    bgd = g[~g.member]
    x = xs[1]
    ax = add_ax(fig, x, y, pw, ph)
    bins = np.linspace(-0.7, 1.0, 35)
    ax.hist(bgd.rho_with_mki67_javelin, bins=bins, density=True, color="#c3ccd1", label=f"Other genes ({len(bgd):,})")
    ax.hist(mem.rho_with_mki67_javelin, bins=bins, density=True, histtype="step", color=RUST, lw=1.0,
            label=f"Signature members ({len(mem)})")
    cuts = mem.groupby("third").rho_with_mki67_javelin.max().sort_values().values[:2]
    for c in cuts:
        ax.axvline(c, color=RUST, lw=0.5, ls=DASH)
    ax.set_xlim(-0.7, 1.0)
    ax.set_xticks([-0.5, 0, 0.5, 1.0])
    ax.set_xticklabels([num(v, 1) for v in (-0.5, 0, 0.5, 1.0)])
    ax.set_xlabel(f"Spearman {RHO} of each gene with {MKI67}")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=1, borderaxespad=0, handlelength=1.2,
              labelspacing=0.3)
    label(fig, x - 14, y - 7, "e")
    title(fig, x, y - 5.6, "Members correlate with proliferation")

    # f, unit check
    eu = read("Fig2f_expression_unit_check.csv").set_index("cohort").loc[cols]
    x = xs[2]
    ax = add_ax(fig, x + 6, y, pw - 6, ph)
    vgrid(ax, [0.25, 0.5, 0.75, 1.0])
    for i, c in enumerate(cols):
        ax.plot([eu.loc[c, "long_genes_median_percentile"], eu.loc[c, "ribosomal_protein_genes_median_percentile"]],
                [i, i], color=LINE, lw=1.0, zorder=1)
        ax.plot(eu.loc[c, "ribosomal_protein_genes_median_percentile"], i, "o", color=NAVY, ms=4, zorder=3)
        ax.plot(eu.loc[c, "long_genes_median_percentile"], i, "D", color=RUST, ms=3.6, zorder=3)
        ax.plot(eu.loc[c, "mki67_median_percentile"], i, "^", color=TEAL, ms=4, zorder=4)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["JAVELIN", "IMmotion150", "Beuselinck"])
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(0.2, 1.03)
    ax.set_xticks([0.25, 0.5, 0.75, 1.0])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Median within-sample percentile")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=NAVY, ms=4, label="Ribosomal protein genes"),
                       Line2D([], [], marker="D", ls="", color=RUST, ms=3.6, label="Nine very long genes"),
                       Line2D([], [], marker="^", ls="", color=TEAL, ms=4, label=MKI67)],
              frameon=False, loc="upper left", bbox_to_anchor=(-0.2, -0.3), ncol=1, borderaxespad=0, labelspacing=0.3,
              handletextpad=0.3)
    label(fig, x - 14, y - 7, "f")
    title(fig, x, y - 5.6, "Unit of expression by cohort")
    save(fig, "Fig2")


# ----------------------------------------------------------------------------- Fig. 3
def marker_kw(agrees, colour, size=4.0):
    return dict(marker="o", ms=size, mfc=colour if agrees else "white", mec=colour, mew=0.8, ls="")


ROB_ROWS = [("Immune", "268-gene score", "All immune cells"),
            ("Immune", "263-gene score, P5 genes removed", "P5 genes removed"),
            ("Immune", "268-gene score, equal UMI depth", "Equal UMI depth"),
            ("Myeloid", "268-gene score", "Myeloid cells only"),
            ("Lymphoid", "268-gene score", "Lymphoid cells only")]


def robustness_panel(ax, rob, cohort, colour, ticks=(-0.15, -0.10, -0.05, 0, 0.05)):
    vgrid(ax, [-0.15, -0.10, -0.05, 0.05])
    ax.axvline(0, color="black", lw=0.5, ls=DASH, zorder=1)
    rng = np.random.default_rng(11)
    for i, (comp, ana, _) in enumerate(ROB_ROWS):
        d = rob[(rob.cohort == cohort) & (rob.comparator == comp) & (rob.analysis == ana)].tumour_minus_comparator
        ax.plot(d, i + rng.uniform(-0.17, 0.17, len(d)), "o", color=colour, ms=2.8, alpha=0.85, zorder=2)
        ax.plot([d.median()] * 2, [i - 0.32, i + 0.32], color="black", lw=1.1, zorder=3)
    ax.set_yticks(range(len(ROB_ROWS)))
    ax.set_yticklabels([r[2] for r in ROB_ROWS])
    ax.set_ylim(len(ROB_ROWS) - 0.4, -0.6)
    ax.set_xlim(-0.17, 0.07)
    ax.set_xticks(list(ticks))
    ax.set_xticklabels([num(v, 2) for v in ticks])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"Tumour {MINUS} comparator")


def fig3():
    comp = read("Fig3a_cell_composition.csv").set_index("donor")
    lin = read("Fig3b_ef_lineage_scores.csv")
    con = read("Fig3c_paired_contrasts.csv")
    eq = read("Fig3d_equal_cells.csv")
    null = read("Fig3g_ED_Fig1e_random_gene_sets.csv")
    rob = read("Fig3h_ED_Fig1f_robustness_contrasts.csv")
    robs = read("Fig3gh_ED_Fig1ef_robustness_summary.csv")
    W, pw, ph = 183, 30, 27
    xs, ys = [14, 60, 106, 152], [8, 8 + 27 + 20]
    fig = new_fig(W, ys[1] + ph + 19)
    order = ["Tumour", "Immune", "Endothelial", "Mural"]

    ax = add_ax(fig, xs[0], ys[0], pw, ph)                                   # a
    pct = comp.div(comp.sum(1), axis=0) * 100
    left = np.zeros(len(pct))
    for k in order + ["Unassigned"]:
        ax.barh(range(len(pct)), pct[k], left=left, color=LINEAGE[k], height=0.72)
        left += pct[k].values
    ax.set_yticks(range(len(pct)))
    ax.set_yticklabels([d.replace("SS_", "") for d in pct.index])
    ax.set_ylim(len(pct) - 0.45, -0.55)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Annotated cells (%)")
    ax.set_ylabel("Donor")
    label(fig, xs[0] - 13, ys[0] - 7, "a")
    title(fig, xs[0], ys[0] - 5.6, "Cell composition")

    ax = add_ax(fig, xs[1], ys[0], pw, ph)                                   # b
    hgrid(ax, [-0.10, -0.05, 0, 0.05])
    w = lin.pivot(index="donor", columns="lineage", values="score")[order]
    for donor, r in w.iterrows():
        ok = r.notna().values
        ax.plot(np.arange(4)[ok], r.values[ok], color=LINE, lw=0.5, zorder=1)
    for j, k in enumerate(order):
        ax.plot(np.full(len(w), j), w[k], "o", color=LINEAGE[k], ms=3.0, zorder=2)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Tum.", "Imm.", "Endo.", "Mural"])
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylim(-0.108, 0.068)
    ax.set_yticks([-0.10, -0.05, 0, 0.05])
    ax.set_yticklabels([num(v, 2) for v in (-0.10, -0.05, 0, 0.05)])
    ax.set_ylabel("Pseudobulk HIF269 score")
    label(fig, xs[1] - 14, ys[0] - 7, "b")
    title(fig, xs[1], ys[0] - 5.6, "Score by lineage")

    ax = add_ax(fig, xs[2], ys[0], pw, ph)                                   # c
    vgrid(ax, [-0.05, 0.05])
    ax.axvline(0, color="black", lw=0.5, ls=DASH, zorder=1)
    rng = np.random.default_rng(3)
    for i, k in enumerate(["Immune", "Endothelial", "Mural"]):
        d = con[con.comparator == k]
        for (_, r), dy in zip(d.iterrows(), rng.uniform(-0.16, 0.16, len(d))):
            ax.plot(r.tumour_minus_comparator, i + dy, zorder=3, **marker_kw(r.geo_label_agrees, LINEAGE[k], 3.2))
        ax.plot([d.tumour_minus_comparator.median()] * 2, [i - 0.3, i + 0.3], color="black", lw=1.1, zorder=4)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["Imm.", "Endo.", "Mural"])
    ax.set_ylim(2.6, -0.6)
    ax.set_xlim(-0.1, 0.1)
    ax.set_xticks([-0.05, 0, 0.05])
    ax.set_xticklabels([num(v, 2) for v in (-0.05, 0, 0.05)])
    ax.set_xlabel(f"Tumour {MINUS} comparator")
    label(fig, xs[2] - 13, ys[0] - 7, "c")
    title(fig, xs[2], ys[0] - 5.6, "Paired contrasts")

    ax = add_ax(fig, xs[3], ys[0], pw - 2, ph)                               # d
    hgrid(ax, [-0.10, -0.05])
    ax.axhline(0, color="black", lw=0.5, ls=DASH, zorder=1)
    for _, r in eq.iterrows():
        ax.plot([0, 1], [r.all_cells, r.equal_cells], color=LINE, lw=0.5, zorder=1)
        for xx, v in ((0, r.all_cells), (1, r.equal_cells)):
            ax.plot(xx, v, zorder=2, **marker_kw(r.geo_label_agrees, NAVY, 3.2))
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["All cells", "100 each"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.13, 0.008)
    ax.set_yticks([-0.10, -0.05, 0])
    ax.set_yticklabels([num(v, 2) for v in (-0.10, -0.05, 0)])
    ax.set_ylabel(f"Tumour {MINUS} immune")
    label(fig, xs[3] - 14, ys[0] - 7, "d")
    title(fig, xs[3], ys[0] - 5.6, "Equal cell numbers")

    t = lin[lin.lineage == "Tumour"]
    for letter, x, xc, yc, xl, yl, ttl in (
            ("e", xs[0], "mki67_pct", "score", f"{MKI67} percentile", "Score (268 genes)", f"Tumour-cell {MKI67}"),
            ("f", xs[1], "p5", "score_no_p5", "P5 percentile", "Score (263 genes)", "Tumour-cell P5 index")):
        ax = add_ax(fig, x, ys[1], pw, ph)
        hgrid(ax, [-0.06, -0.04, -0.02, 0, 0.02])
        for _, r in t.iterrows():
            ax.plot(r[xc], r[yc], zorder=2, **marker_kw(r.geo_label_agrees, NAVY, 4.0))
        rho = t[[xc, yc]].corr(method="spearman").iloc[0, 1]
        ax.text(0.05, 0.95, f"$\\mathit{{n}}$ = {len(t)}   {RHO} = {rho:.2f}", transform=ax.transAxes, fontsize=6, va="top")
        pad = (t[xc].max() - t[xc].min()) * 0.12
        ax.set_xlim(t[xc].min() - pad, t[xc].max() + pad)
        ax.set_ylim(-0.07, 0.026)
        ax.set_yticks([-0.06, -0.04, -0.02, 0, 0.02])
        ax.set_yticklabels([num(v, 2) for v in (-0.06, -0.04, -0.02, 0, 0.02)])
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
        label(fig, x - 13, ys[1] - 7, letter)
        title(fig, x, ys[1] - 5.6, ttl)

    ax = add_ax(fig, xs[2], ys[1], pw, ph)                                   # g
    bins = np.linspace(-0.08, 0.04, 41)
    for cohort, col in (("GSE159115", NAVY), ("GSE242299", TEAL)):
        ax.hist(null[null.cohort == cohort].median_tumour_minus_immune, bins=bins, color=col, alpha=0.45, lw=0)
        obs = robs[(robs.cohort == cohort) & (robs.analysis == "abundance-matched random gene sets")]["median"].iloc[0]
        ax.axvline(obs, color=col, lw=1.2)
    ax.set_xlim(-0.08, 0.04)
    ax.set_xticks([-0.08, -0.04, 0, 0.04])
    ax.set_xticklabels([num(v, 2) for v in (-0.08, -0.04, 0, 0.04)])
    ax.set_xlabel(f"Median tumour {MINUS} immune")
    ax.set_ylabel("Random gene sets")
    label(fig, xs[2] - 13, ys[1] - 7, "g")
    title(fig, xs[2], ys[1] - 5.6, "Specificity")

    ax = add_ax(fig, xs[3] + 6, ys[1], pw - 8, ph)                           # h
    robustness_panel(ax, rob, "GSE159115", NAVY, ticks=(-0.10, 0))
    label(fig, xs[3] - 14, ys[1] - 7, "h")
    title(fig, xs[3] - 9, ys[1] - 5.6, "Robustness (discovery cohort)")

    lax = add_ax(fig, 0, ys[1] + ph + 11, W, 6)
    lax.axis("off")
    handles = [Rectangle((0, 0), 1, 1, fc=c, label=k) for k, c in LINEAGE.items()]
    handles += [Line2D([], [], label="GEO and publication labels agree", **marker_kw(True, NAVY, 4)),
                Line2D([], [], label="Tumour status from author records", **marker_kw(False, NAVY, 4)),
                Rectangle((0, 0), 1, 1, fc=NAVY, alpha=0.45, label=f"GSE159115 ({pl('g')})"),
                Rectangle((0, 0), 1, 1, fc=TEAL, alpha=0.45, label=f"GSE242299 ({pl('g')})")]
    lax.legend(handles=handles, loc="center", ncol=9, frameon=False, handlelength=0.9, handleheight=0.8,
               handletextpad=0.35, columnspacing=1.0, fontsize=5.6)
    save(fig, "Fig3")


# ----------------------------------------------------------------------------- Fig. 4
def fig4():
    cox = read("Fig4ac_cox_models.csv")
    ctrl = read("Fig4d_control_gene_sets.csv")
    curves, ksum = read("Fig4b_Fig5d_ED_Fig2_km_curves.csv"), read("Fig4b_Fig5d_ED_Fig2_km_summary.csv")
    W = 183
    fig = new_fig(W, 110)
    models = ["HIF269 alone", "adjusted for MKI67", "adjusted for P5"]
    labels = ["HIF269 alone", f"+ {MKI67}", "+ P5 index"]
    colours = [NAVY, TEAL, RUST]
    pw, ph, y0, xs = 43, 25, 12, [27, 78, 129]
    label(fig, 1, 1.5, "a")
    for k, cohort in enumerate(("JAVELIN", "IMmotion150", "Beuselinck")):
        d = cox[cox.cohort == cohort].set_index("model")
        ax = add_ax(fig, xs[k], y0, pw, ph)
        hr_axis(ax)
        for i, m in enumerate(models):
            h, lo, hi = d.loc[m, ["hr", "ci_low", "ci_high"]]
            forest_point(ax, i, h, lo, hi, colours[i], ms=3.8)
            ax.text(h, i - 0.24, f"{h:.2f} ({lo:.2f}–{hi:.2f})", ha="center", va="bottom", fontsize=5.5,
                    color=colours[i], zorder=4, bbox=dict(fc="white", ec="none", pad=0.4))
        ax.set_ylim(2.5, -0.65)
        ax.set_yticks(range(3))
        ax.set_yticklabels(labels if k == 0 else [])
        ax.set_xlabel("PFS hazard ratio per reference s.d.")
        title(fig, xs[k], y0 - 9.6, COHORT_NAME[cohort])
        fig.text(xs[k] / W, 1 - (y0 - 6.2) / fig._h, f"{int(d.patients.iloc[0])} patients, {int(d.events.iloc[0])} events",
                 fontsize=6, ha="left", va="top", color=GREY)

    by, bh = y0 + ph + 23, 29
    ax = add_ax(fig, 15, by, 40, bh)                                         # b
    km_panel(ax, curves, ksum, "JAVELIN Renal 101", "Sunitinib", 24)
    label(fig, 1, by - 7, "b")
    title(fig, 15, by - 5.6, "PFS by third of HIF269, JAVELIN sunitinib")

    ax = add_ax(fig, 86, by, 32, bh)                                         # c
    vgrid(ax, (2, 4, 6, 8, 10))
    for i, cohort in enumerate(("JAVELIN", "IMmotion150", "Beuselinck")):
        d = cox[cox.cohort == cohort].set_index("model")
        a, b = d.loc["adjusted for MKI67", "vif"], d.loc["adjusted for P5", "vif"]
        ax.plot([a, b], [i, i], color=LINE, lw=1.2, zorder=1)
        ax.plot(a, i, "o", color=TEAL, ms=4, zorder=3)
        ax.plot(b, i, "D", color=RUST, ms=3.6, zorder=3)
        ax.text(a, i - 0.2, f"{a:.1f}", fontsize=5.5, ha="center", va="bottom", color=TEAL)
        ax.text(b, i - 0.2, f"{b:.1f}", fontsize=5.5, ha="center", va="bottom", color=RUST)
    ax.set_xlim(0, 11)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ax.set_ylim(2.6, -0.75)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["JAVELIN", "IMmotion150", "Beuselinck"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Variance inflation factor")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=TEAL, ms=4, label=f"With {MKI67}"),
                       Line2D([], [], marker="D", ls="", color=RUST, ms=3.6, label="With P5")],
              loc="upper left", bbox_to_anchor=(-0.1, -0.3), ncol=2, frameon=False, handletextpad=0.3,
              columnspacing=1.0, borderaxespad=0)
    label(fig, 66, by - 7, "c")
    title(fig, 71, by - 5.6, "Collinearity of HIF269")

    cx, cw = 145, 34                                                         # d
    ax = add_ax(fig, cx, by, cw, bh)
    vgrid(ax, (25, 50, 75, 100))
    for i, r in ctrl.iterrows():
        a = 100 * r.abundance_ge_target / r.n_sets
        b = 100 * r.abundance_and_proliferation_ge_target / r.n_sets
        ax.plot([a, b], [i, i], color=LINE, lw=1.2, zorder=1)
        ax.plot(a, i, "o", color=NAVY, ms=4, zorder=3, clip_on=False)
        ax.plot(b, i, "D", color=RUST, ms=3.6, zorder=3, clip_on=False)
        ax.text(a + 3, i - 0.2, f"{a:.1f}", fontsize=5.5, ha="left", va="bottom", color=NAVY)
        ax.text(b + (3 if b < 60 else -3), i - 0.2, f"{b:.1f}", fontsize=5.5, ha="left" if b < 60 else "right",
                va="bottom", color=RUST)
    ax.set_xlim(-5, 103)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.spines["bottom"].set_bounds(0, 100)
    ax.set_ylim(2.6, -0.75)
    ax.set_yticks(range(3))
    ax.set_yticklabels([f"{c}\n(Z = {z:.2f})" for c, z in zip(ctrl.cohort, ctrl.target_z)])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Control sets with Z ≥ target (%)")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=NAVY, ms=4, label="Matched on abundance"),
                       Line2D([], [], marker="D", ls="", color=RUST, ms=3.6, label=f"and on correlation with {MKI67}")],
              loc="upper left", bbox_to_anchor=(-0.55, -0.3), ncol=1, frameon=False, handletextpad=0.3,
              borderaxespad=0, labelspacing=0.3)
    label(fig, 124, by - 7, "d")
    title(fig, 129, by - 5.6, "Matched control gene sets")
    save(fig, "Fig4")


# ----------------------------------------------------------------------------- Fig. 5
ARM_ORDER = [("JAVELIN Renal 101", "Sunitinib"), ("IMmotion150", "Sunitinib"), ("Beuselinck", "Sunitinib"),
             ("JAVELIN Renal 101", "Avelumab + axitinib"), ("IMmotion150", "Atezolizumab + bevacizumab"),
             ("IMmotion150", "Atezolizumab"), ("CheckMate 025", "Nivolumab"), ("CheckMate 010", "Nivolumab"),
             ("CheckMate 009", "Nivolumab"), ("CheckMate 025", "Everolimus")]


def fig5():
    arms = read("Fig5ab_all_arms_cox.csv")
    pooled = read("Fig5a_pooled_hazard_ratios.csv")
    inter = read("Fig5c_treatment_interactions.csv")
    sub = read("Fig5e_subscore_pooled.csv")
    curves, ksum = read("Fig4b_Fig5d_ED_Fig2_km_curves.csv"), read("Fig4b_Fig5d_ED_Fig2_km_summary.csv")
    W = 183
    y0, ph = 11, 62
    fig = new_fig(W, y0 + ph + 68)
    models = [("HIF269 alone", "HIF269 alone"), ("adjusted for MKI67", f"Adjusted for {MKI67}"), ("adjusted for P5", "Adjusted for P5")]
    xs, pw = [64, 104, 144], 35
    # rows with a gap between drug classes, then the pooled estimate
    ypos, labels_, classes, y = [], [], [], 0.0
    prev = None
    for trial, arm in ARM_ORDER:
        r = arms[(arms.trial == trial) & (arms.arm == arm) & (arms.model == "HIF269 alone")].iloc[0]
        if prev is not None and r.drug_class != prev:
            y += 0.55
        ypos.append(y)
        labels_.append(f"{arm}  ·  {trial}  ({int(r.patients)}/{int(r.events)})")
        classes.append(r.drug_class)
        prev = r.drug_class
        y += 1
    y_pool = y + 0.7
    label(fig, 1, 1.5, "a")
    for k, (m, ttl) in enumerate(models):
        ax = add_ax(fig, xs[k], y0, pw, ph)
        hr_axis(ax, 0.2, 5.2)
        for (trial, arm), yy, cls in zip(ARM_ORDER, ypos, classes):
            r = arms[(arms.trial == trial) & (arms.arm == arm) & (arms.model == m)].iloc[0]
            forest_point(ax, yy, r.hr, r.ci_low, r.ci_high, CLASS_COL[cls], ms=3.4, xmax=5.0, cap=0.16)
        p = pooled[(pooled.model == m) & (pooled.group == "All arms")].iloc[0]
        ax.add_patch(Polygon([(p.ci_low, y_pool), (p.hr, y_pool - 0.3), (p.ci_high, y_pool), (p.hr, y_pool + 0.3)],
                             closed=True, fc="black", ec="black", zorder=3))
        ax.text(p.ci_high * 1.12, y_pool, f"{p.hr:.2f} ({p.ci_low:.2f}–{p.ci_high:.2f})", fontsize=5.5, va="center")
        ax.set_ylim(y_pool + 0.8, -0.7)
        ax.set_yticks(ypos + [y_pool])
        ax.set_yticklabels((labels_ + ["All arms, fixed-effect pooled"]) if k == 0 else [])
        ax.set_xlabel("PFS hazard ratio per reference s.d." if k == 1 else "")
        title(fig, xs[k], y0 - 5.6, ttl)
    fig.legend(handles=[Rectangle((0, 0), 1, 1, fc=c, label=k) for k, c in CLASS_COL.items()], loc="upper left",
               bbox_to_anchor=(4 / W, 1 - (y0 - 9.5) / fig._h), frameon=False, ncol=2, handlelength=0.9, handleheight=0.8,
               handletextpad=0.4, columnspacing=1.0, fontsize=5.6)

    by, bh = y0 + ph + 23, 30
    # b, risk-adjusted models in CheckMate 025
    ax = add_ax(fig, 31, by, 22, bh)
    hr_axis(ax, 0.4, 2.6, ticks=(0.5, 1, 2))
    rows = [("Everolimus", "adjusted for MKI67", f"+ {MKI67}"), ("Everolimus", "adjusted for MKI67 and MSKCC", "+ MSKCC"),
            ("Everolimus", "adjusted for MKI67 and IMDC", "+ IMDC"),
            ("Nivolumab", "adjusted for MKI67", f"+ {MKI67}"), ("Nivolumab", "adjusted for MKI67 and MSKCC", "+ MSKCC"),
            ("Nivolumab", "adjusted for MKI67 and IMDC", "+ IMDC")]
    yy = [0, 1, 2, 3.6, 4.6, 5.6]
    for (arm, m, _), y in zip(rows, yy):
        r = arms[(arms.trial == "CheckMate 025") & (arms.arm == arm) & (arms.model == m)].iloc[0]
        forest_point(ax, y, r.hr, r.ci_low, r.ci_high, CLASS_COL["mTOR inhibitor" if arm == "Everolimus" else "PD-(L)1 alone"],
                     ms=3.4, cap=0.16)
    ax.set_yticks(yy)
    ax.set_yticklabels([r[2] for r in rows])
    ax.set_ylim(6.3, -1.4)
    for yy_, txt, col in ((-0.85, "Everolimus", RUST), (2.75, "Nivolumab", PURPLE)):
        ax.text(-0.08, yy_, txt, fontsize=6, color=col, va="center", ha="right", fontweight="bold",
                transform=ax.get_yaxis_transform())
    ax.set_xlabel("Hazard ratio")
    label(fig, 1, by - 7, "b")
    title(fig, 6, by - 5.6, "Risk-adjusted, CheckMate 025")

    # c, treatment-by-score interactions
    ax = add_ax(fig, 87, by, 22, bh)
    hr_axis(ax, 0.4, 3.2, ticks=(0.5, 1, 2))
    comps = [("JAVELIN Renal 101", "Avelumab + axitinib", "Avel. + axi.\nvs sunitinib"),
             ("IMmotion150", "Atezolizumab + bevacizumab", "Atezo. + bev.\nvs sunitinib"),
             ("IMmotion150", "Atezolizumab", "Atezolizumab\nvs sunitinib"),
             ("CheckMate 025", "Nivolumab", "Nivolumab\nvs everolimus")]
    for i, (trial, exp, _) in enumerate(comps):
        r = inter[(inter.trial == trial) & (inter.experimental == exp) & (inter.model == "adjusted for MKI67")].iloc[0]
        forest_point(ax, i, r.hr_ratio, r.ci_low, r.ci_high, "black", ms=3.4, xmax=3.1, cap=0.14)
    ax.set_yticks(range(len(comps)))
    ax.set_yticklabels([c[2] for c in comps])
    ax.set_ylim(len(comps) - 0.4, -0.6)
    ax.set_xlabel("Ratio of hazard ratios")
    label(fig, 59, by - 7, "c")
    title(fig, 64, by - 5.6, "Score-by-treatment interaction")

    # d, Kaplan-Meier curves in the everolimus arm
    ax = add_ax(fig, 122, by, 24, bh)
    km_panel(ax, curves, ksum, "CheckMate 025", "Everolimus", 24)
    label(fig, 111, by - 7, "d")
    title(fig, 116, by - 5.6, "Everolimus, CheckMate 025")

    # e, which members carry the association
    ax = add_ax(fig, 161, by, 19, bh)
    hr_axis(ax, 0.85, 1.95, ticks=(1, 1.5))
    thirds = ["Lowest third", "Middle third", "Highest third"]
    for i, t in enumerate(thirds):
        for j, (m, col, mk) in enumerate((("alone", NAVY, "o"), ("adjusted for MKI67", TEAL, "D"))):
            r = sub[(sub.third == t) & (sub.model == m)].iloc[0]
            forest_point(ax, i + (j - 0.5) * 0.36, r.hr, r.ci_low, r.ci_high, col, marker=mk, ms=3.2, cap=0.1)
    ax.set_yticks(range(3))
    ax.set_yticklabels(["Lowest", "Middle", "Highest"])
    ax.set_ylim(2.6, -0.6)
    ax.set_xlabel("Pooled HR")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=NAVY, ms=3.4, label="Alone"),
                       Line2D([], [], marker="D", ls="", color=TEAL, ms=3.2, label=f"+ {MKI67}")],
              loc="upper left", bbox_to_anchor=(-0.75, -0.3), ncol=2, frameon=False, handletextpad=0.2, columnspacing=0.8,
              borderaxespad=0)
    label(fig, 148, by - 7, "e")
    title(fig, 153, by - 5.6, "Sub-scores by third")
    save(fig, "Fig5")


# ----------------------------------------------------------------------------- Fig. 6
def fig6():
    cv = read("Fig6a_cv_brier.csv")
    sc = read("Fig2abc_Fig6b_patient_scores.csv")
    hull = read("Fig6b_development_hull.csv")
    perf = read("Fig6c_performance_by_penalty.csv")
    diff = read("Fig6de_external_differences.csv")
    cal = read("Fig6f_calibration.csv")
    W, pw, ph = 183, 40, 30
    xs, ys = [17, 78, 139], [8, 8 + ph + 34]
    fig = new_fig(W, ys[1] + ph + 26)
    pens = [0.001, 0.01, 0.1]
    mstyle = {"MKI67 linear Cox": (NAVY, "o", f"{MKI67} linear Cox"), "Two-input linear Cox": (TEAL, "D", "Two-input linear Cox"),
              "Two-input neural Cox": (RUST, "^", "Two-input neural Cox")}

    ax = add_ax(fig, xs[0], ys[0], pw, ph)                                   # a
    hgrid(ax, [0.205, 0.210, 0.215, 0.220])
    for k, (m, (col, mk, lab)) in enumerate(mstyle.items()):
        d = cv[cv.model == m].set_index("penalty").loc[pens]
        ax.errorbar(np.arange(3) + (k - 1) * 0.08, d["mean"], yerr=d["std"], color=col, marker=mk, ms=3.4, lw=0.8,
                    capsize=1.5, capthick=0.6, elinewidth=0.6, label=lab)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["0.001", "0.01", "0.1"])
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(0.202, 0.2235)
    ax.set_yticks([0.205, 0.210, 0.215, 0.220])
    ax.set_xlabel("Penalty strength")
    ax.set_ylabel("IPCW Brier error at 12 months")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=1, handlelength=1.6, borderaxespad=0,
              labelspacing=0.3)
    label(fig, xs[0] - 16, ys[0] - 7, "a")
    title(fig, xs[0], ys[0] - 5.6, "Repeated five-fold tuning")

    ax = add_ax(fig, xs[1], ys[0], pw, ph)                                   # b
    dev = sc[sc.cohort == "JAVELIN"]
    ax.add_patch(Polygon(hull[["mki67_pct", "hif_raw"]].values, closed=True, fc="#dee8f1", ec=NAVY, lw=0.8, zorder=1))
    ax.scatter(dev.mki67_percentile, dev.hif269_raw, s=2, color=NAVY, alpha=0.35, lw=0, zorder=2)
    for cohort, mk, size in (("IMmotion150", "o", 5), ("Beuselinck", "^", 7)):
        d = sc[sc.cohort == cohort]
        ax.scatter(d.mki67_percentile, d.hif269_raw, s=size, marker=mk, color=COHORT_COL[cohort], alpha=0.8, lw=0, zorder=3)
    ax.set_xlim(0.18, 1.02)
    ax.set_ylim(-0.17, 0.17)
    ax.set_xticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticks([-0.1, 0, 0.1])
    ax.set_yticklabels([num(v, 1) for v in (-0.1, 0, 0.1)])
    ax.set_xlabel(f"{MKI67} percentile")
    ax.set_ylabel("HIF269 raw score")
    ax.legend(handles=[Rectangle((0, 0), 1, 1, fc="#dee8f1", ec=NAVY, lw=0.8, label="JAVELIN (hull and patients)"),
                       Line2D([], [], marker="o", ls="", color=TEAL, ms=3, label="IMmotion150"),
                       Line2D([], [], marker="^", ls="", color=RUST, ms=3.4, label="Beuselinck")],
              frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=1, borderaxespad=0, labelspacing=0.3,
              handlelength=1.2)
    label(fig, xs[1] - 16, ys[0] - 7, "b")
    title(fig, xs[1], ys[0] - 5.6, "Inputs across cohorts")

    ax = add_ax(fig, xs[2], ys[0], pw, ph)                                   # c
    hgrid(ax, [0.25, 0.30, 0.35])
    ext = perf[perf.role == "external"]
    for cohort in ("IMmotion150", "Beuselinck"):
        col = COHORT_COL[cohort]
        for m, ls, mk in (("Two-input linear Cox", "-", "D"), ("Two-input neural Cox", DASH, "^")):
            d = ext[(ext.cohort == cohort) & (ext.model == m)].set_index("penalty").loc[pens]
            ax.plot(range(3), d.brier_12m, color=col, ls=ls, marker=mk, ms=3.4, lw=0.8)
        ref = ext[ext.cohort == cohort].km_reference_brier.iloc[0]
        ax.plot([-0.3, 2.3], [ref, ref], color=col, lw=0.6, ls=(0, (1, 1.5)))
    ax.set_xticks(range(3))
    ax.set_xticklabels(["0.001", "0.01", "0.1"])
    ax.set_xlim(-0.4, 2.4)
    ax.set_ylim(0.22, 0.36)
    ax.set_yticks([0.25, 0.30, 0.35])
    ax.set_xlabel("Penalty strength")
    ax.set_ylabel("External Brier error at 12 months")
    ax.legend(handles=[Line2D([], [], color=GREY, marker="D", ms=3, lw=0.8, label="Two-input linear Cox"),
                       Line2D([], [], color=GREY, marker="^", ms=3, lw=0.8, ls=DASH, label="Two-input neural Cox"),
                       Line2D([], [], color=GREY, lw=0.6, ls=(0, (1, 1.5)), label="Kaplan–Meier reference")],
              frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.3), ncol=1, borderaxespad=0, labelspacing=0.3,
              handlelength=1.8, title=f"Cohort colours as in {pl('b')}", title_fontsize=6, alignment="left")
    label(fig, xs[2] - 16, ys[0] - 7, "c")
    title(fig, xs[2], ys[0] - 5.6, "Transfer by penalty")

    comps = list(diff.comparison.unique())
    cstyle = {comps[0]: (NAVY, "o"), comps[1]: (RUST, "D")}
    for letter, x, key, lo, hi, xl, ttl, ticks in (
            ("d", xs[0] + 5, "brier_reference_minus_challenger", "brier_ci_low", "brier_ci_high",
             f"Brier(reference) {MINUS} Brier(challenger)", "External Brier error", [-0.2, -0.1, 0, 0.1]),
            ("e", xs[1] + 5, "c_challenger_minus_reference", "c_ci_low", "c_ci_high",
             f"C(challenger) {MINUS} C(reference)", "External concordance", [-0.3, -0.2, -0.1, 0, 0.1])):
        ax = add_ax(fig, x, ys[1], pw - 5, ph)
        vgrid(ax, [t for t in ticks if t != 0])
        ax.axvline(0, color="black", lw=0.5, ls=DASH, zorder=1)
        for i, cohort in enumerate(("IMmotion150", "Beuselinck")):
            for j, c in enumerate(comps):
                r = diff[(diff.cohort == cohort) & (diff.comparison == c)].iloc[0]
                col, mk = cstyle[c]
                forest_point(ax, i + (j - 0.5) * 0.34, r[key], r[lo], r[hi], col, marker=mk, ms=3.6, cap=0.07)
        ax.set_yticks([0, 1])
        ax.set_yticklabels(["IMmotion150", "Beuselinck"])
        ax.set_ylim(1.55, -0.55)
        ax.set_xlim(ticks[0] - 0.06, ticks[-1] + 0.06)
        ax.set_xticks(ticks)
        ax.set_xticklabels([num(t, 1) for t in ticks])
        ax.set_xlabel(xl)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        label(fig, x - 21, ys[1] - 7, letter)
        title(fig, x - 16, ys[1] - 5.6, ttl + ", penalty 0.001")

    ax = add_ax(fig, xs[2], ys[1], ph, ph)                                   # f, calibration (square)
    ax.plot([0, 1], [0, 1], color="black", lw=0.5, ls=DASH, zorder=1)
    for cohort in ("IMmotion150", "Beuselinck"):
        col = COHORT_COL[cohort]
        for m, filled, ls in (("Two-input linear Cox", True, "-"), ("Two-input neural Cox", False, DASH)):
            d = cal[(cal.cohort == cohort) & (cal.model == m)].sort_values("mean_predicted_pfs_12m")
            ax.plot(d.mean_predicted_pfs_12m, d.km_pfs_12m, color=col, lw=0.7, ls=ls, zorder=2)
            for _, r in d.iterrows():
                ax.plot([r.mean_predicted_pfs_12m] * 2, [r.km_ci_low, r.km_ci_high], color=col, lw=0.6, zorder=2)
                ax.plot(r.mean_predicted_pfs_12m, r.km_pfs_12m, "D" if filled else "^", ms=3.4, mfc=col if filled else "white",
                        mec=col, mew=0.8, zorder=3)
    ax.set_xlim(0, 0.82)
    ax.set_ylim(0, 0.82)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.set_xlabel("Mean predicted PFS at 12 months")
    ax.set_ylabel("Kaplan–Meier PFS at 12 months")
    label(fig, xs[2] - 16, ys[1] - 7, "f")
    title(fig, xs[2], ys[1] - 5.6, "External calibration by third")

    lax = add_ax(fig, 0, ys[1] + ph + 12, W, 12)
    lax.axis("off")
    lax.legend(handles=[Line2D([], [], marker="o", ls="", color=NAVY, ms=4, label=f"Add HIF269 to the {MKI67}-only linear Cox model ({pl('d, e')})"),
                        Line2D([], [], marker="D", ls="", color=RUST, ms=3.6,
                               label=f"Replace the two-input linear Cox model with the neural Cox model ({pl('d, e')})"),
                        Line2D([], [], marker="D", color=GREY, ms=3.4, lw=0.7, label=f"Two-input linear Cox ({pl('f')})"),
                        Line2D([], [], marker="^", color=GREY, mfc="white", ms=3.4, lw=0.7, ls=DASH, label=f"Two-input neural Cox ({pl('f')})")],
               loc="center", ncol=2, frameon=False, handletextpad=0.4, columnspacing=2.0, labelspacing=0.4)
    save(fig, "Fig6")


# ----------------------------------------------------------------------------- Fig. 7
def info(events, r2, var=1.0):
    return events * var * (1 - r2)


def ci_factor(events, r2):
    return math.exp(1.959964 / math.sqrt(info(events, r2)))


def power(events, r2, hr):
    return N01.cdf(abs(math.log(hr)) * math.sqrt(info(events, r2)) - 1.959964)


def fig7():
    cox = read("Fig4ac_cox_models.csv").set_index(["cohort", "model"])
    hr_ref = round(float(cox.loc[("JAVELIN", "adjusted for MKI67"), "hr"]), 2)
    r2_p5 = round(1 - 1 / float(cox.loc[("JAVELIN", "adjusted for P5"), "vif"]), 2)
    W, H = 183, 112
    fig = new_fig(W, H)
    cv = canvas(fig)

    def box(x, y, w, h, head, body, col, fill="white"):
        cv.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=col, lw=0.7))
        cv.text(x + 2.2, y + 2.0, head, fontsize=6.5, fontweight="bold", va="top", color=col)
        cv.text(x + 2.2, y + 5.6, body, fontsize=6, va="top", linespacing=1.25)

    bw, bh, gap, x0 = 40.5, 15.5, 4.5, 6
    xs = [x0 + i * (bw + gap) for i in range(4)]
    rows = [("a", "LITESPARK-013 (primary analysis set)", 7, NAVY, [
                ("Randomized", "154 patients\n120 mg, n = 76; 200 mg, n = 78"),
                ("RNA-seq evaluable", "109 patients reported\n(both doses pooled)"),
                ("Linked analysis set", "Pretreatment tissue, score,\nIMDC and PFS: n unknown"),
                ("Primary test", "Continuous HIF269; baseline\nhazard stratified by dose")]),
            ("b", "LITESPARK-005 (independent validation)", 35, TEAL, [
                ("Randomized", "746 patients\nbelzutifan 374; everolimus 372"),
                ("RNA-assayed subset", "Numbers by arm\nnot reported"),
                ("Linked analysis set", "Eligible patients and events\nby arm: n unknown"),
                ("Tests", "Belzutifan arm first; score ×\ntreatment if both arms scored")])]
    for letter, ttl, y, col, items in rows:
        label(fig, 1, y - 5.5, letter)
        cv.text(x0, y - 4.2, ttl, fontsize=7, va="top")
        for i, (head, body) in enumerate(items):
            unknown = "unknown" in body or "not reported" in body
            box(xs[i], y, bw, bh, head, body, col, fill="#f6f1ee" if unknown else "white")
            if i < 3:
                cv.add_patch(FancyArrowPatch((xs[i] + bw + 0.3, y + bh / 2), (xs[i + 1] - 0.3, y + bh / 2),
                                             arrowstyle="-|>", mutation_scale=5, lw=0.6, color="black"))
    y = 64
    label(fig, 1, y - 5.5, "c")
    cv.text(x0, y - 4.2, "Prespecified nested models", fontsize=7, va="top")
    box(x0, y, 50, 12.5, "Reduced model", f"{MKI67} + IMDC risk group (three levels)", NAVY)
    box(x0, y + 16, 50, 12.5, "Full model", "Reduced model + HIF269 (per reference s.d.)", TEAL)
    box(x0, y + 32, 50, 12.5, "Readout", "1-d.f. likelihood-ratio test, two-sided;\nadjusted HR with 95% CI", RUST)
    for yy in (y + 12.5, y + 28.5):
        cv.add_patch(FancyArrowPatch((x0 + 25, yy + 0.3), (x0 + 25, yy + 3.2), arrowstyle="-|>", mutation_scale=5,
                                     lw=0.6, color="black"))
    ev = np.arange(20, 201)
    ax = add_ax(fig, 76, y + 1.5, 42, 35)
    for r2, ls in ((0.75, "-"), (r2_p5, DASH)):
        ax.plot(ev, [ci_factor(e, r2) for e in ev], color=NAVY, ls=ls, lw=1.0, label=f"R$^2$ = {r2:.2f}")
    for e in (50, 80):
        ax.plot(e, ci_factor(e, 0.75), "o", color=NAVY, ms=3.2)
        ax.text(e - 3, ci_factor(e, 0.75) - 0.06, f"{ci_factor(e, 0.75):.2f}", fontsize=5.5, color=NAVY, ha="right", va="top")
    ax.set_xlim(20, 200)
    ax.set_ylim(1, 3.5)
    ax.set_xticks([20, 50, 100, 150, 200])
    ax.set_xlabel("PFS events in the analysis set")
    ax.set_ylabel("95% CI fold-width around the HR")
    ax.legend(frameon=False, loc="upper right", handlelength=1.8, borderaxespad=0.2)
    label(fig, 62, y - 5.5, "d")
    cv.text(76, y - 4.2, "Precision of the adjusted HR", fontsize=7, va="top")
    ax = add_ax(fig, 134, y + 1.5, 36, 35)
    ax.axhline(0.8, color=GRID, lw=0.6, zorder=0)
    rows_out = []
    for hrv, col in ((1.3, TEAL), (hr_ref, NAVY), (2.0, RUST)):
        ax.plot(ev, [power(e, 0.75, hrv) for e in ev], color=col, lw=1.0)
        ax.text(203, power(200, 0.75, hrv), f"HR {hrv:g}", fontsize=5.5, color=col, va="center", ha="left", clip_on=False)
    ax.set_xlim(20, 200)
    ax.set_ylim(0, 1)
    ax.set_xticks([20, 50, 100, 150, 200])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("PFS events in the analysis set")
    ax.set_ylabel("Power (two-sided α = 0.05)")
    label(fig, 121, y - 5.5, "e")
    cv.text(134, y - 4.2, "Power at R$^2$ = 0.75", fontsize=7, va="top")
    for e in (30, 50, 80, 100, 150, 200):
        for r2 in (0.75, r2_p5):
            rows_out.append([e, r2, round(info(e, r2), 2), round(ci_factor(e, r2), 3)] +
                            [round(power(e, r2, h), 3) for h in (1.3, hr_ref, 2.0)] +
                            [round(math.exp((1.959964 + N01.inv_cdf(0.8)) / math.sqrt(info(e, r2))), 3)])
    pd.DataFrame(rows_out, columns=["pfs_events", "r2_explained_by_covariates", "effective_information", "ci95_fold_width",
                                    "power_hr_1.30", f"power_hr_{hr_ref:.2f}", "power_hr_2.00",
                                    "hr_detectable_at_80pct_power"]).to_csv(os.path.join(SRC, "Fig7de_precision_power.csv"), index=False)
    save(fig, "Fig7")


# ----------------------------------------------------------------------------- Extended Data Fig. 1
def ed_fig1():
    ps = read("ED_Fig1ad_patient_scores.csv")
    cb = read("ED_Fig1b_common_background.csv")
    eq = read("ED_Fig1c_equal_cells.csv")
    rob = read("Fig3h_ED_Fig1f_robustness_contrasts.csv")
    W, pw, ph = 183, 42, 30
    xs, ys = [18, 80, 142], [8, 8 + 30 + 20]
    fig = new_fig(W, ys[1] + ph + 12)
    w = ps.pivot(index="patient", columns="compartment", values="score")

    ax = add_ax(fig, xs[0], ys[0], pw, ph)                                   # a
    hgrid(ax, [-0.10, -0.05, 0])
    for _, r in w.iterrows():
        ax.plot([0, 1], [r.Tumour, r.Immune], color=LINE, lw=0.6, zorder=1)
    ax.plot(np.zeros(len(w)), w.Tumour, "o", color=LINEAGE["Tumour"], ms=3.4, zorder=2)
    ax.plot(np.ones(len(w)), w.Immune, "o", color=LINEAGE["Immune"], ms=3.4, zorder=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Tumour cells", "Immune cells"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.112, 0.03)
    ax.set_yticks([-0.10, -0.05, 0])
    ax.set_yticklabels([num(v, 2) for v in (-0.10, -0.05, 0)])
    ax.set_ylabel("Pseudobulk HIF269 score")
    label(fig, xs[0] - 16, ys[0] - 7, "a")
    title(fig, xs[0], ys[0] - 5.6, "Matched compartments, GSE242299")

    ax = add_ax(fig, xs[1], ys[0], pw, ph)                                   # b
    hgrid(ax, [-0.08, -0.04, 0.04])
    ax.axhline(0, color="black", lw=0.5, ls=DASH, zorder=1)
    rng = np.random.default_rng(5)
    for i, (cohort, col) in enumerate((("GSE159115", NAVY), ("GSE242299", TEAL))):
        d = cb[cb.cohort == cohort].tumour_minus_immune
        ax.plot(i + rng.uniform(-0.13, 0.13, len(d)), d, "o", color=col, ms=3.4, zorder=2)
        ax.plot([i - 0.24, i + 0.24], [d.median()] * 2, color="black", lw=1.2, zorder=3)
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"GSE159115\n({(cb.cohort == 'GSE159115').sum()} patients)",
                        f"GSE242299\n({(cb.cohort == 'GSE242299').sum()} patients)"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.1, 0.04)
    ax.set_yticks([-0.08, -0.04, 0, 0.04])
    ax.set_yticklabels([num(v, 2) for v in (-0.08, -0.04, 0, 0.04)])
    ax.set_ylabel(f"Tumour {MINUS} immune score")
    label(fig, xs[1] - 16, ys[0] - 7, "b")
    title(fig, xs[1], ys[0] - 5.6, "Shared gene background")

    ax = add_ax(fig, xs[2], ys[0], pw - 4, ph)                               # c
    hgrid(ax, [-0.08, -0.06, -0.04, -0.02])
    ax.axhline(0, color="black", lw=0.5, ls=DASH, zorder=1)
    for _, r in eq.iterrows():
        ax.plot([0, 1], [r.all_cells, r.equal_cells], color=LINE, lw=0.6, zorder=1)
    ax.plot(np.zeros(len(eq)), eq.all_cells, "o", color=TEAL, ms=3.4, zorder=2)
    ax.plot(np.ones(len(eq)), eq.equal_cells, "o", color=NAVY, ms=3.4, zorder=2)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["All cells", "100 each"])
    ax.set_xlim(-0.35, 1.35)
    ax.set_ylim(-0.1, 0.006)
    ax.set_yticks([-0.08, -0.06, -0.04, -0.02, 0])
    ax.set_yticklabels([num(v, 2) for v in (-0.08, -0.06, -0.04, -0.02, 0)])
    ax.set_ylabel(f"Tumour {MINUS} immune score")
    ax.text(0.97, 0.05, f"{len(eq)} eligible patients", transform=ax.transAxes, fontsize=6, color=GREY, ha="right")
    label(fig, xs[2] - 16, ys[0] - 7, "c")
    title(fig, xs[2], ys[0] - 5.6, "Equal cell numbers, GSE242299")

    ax = add_ax(fig, xs[0], ys[1], pw, ph)                                   # d
    t = ps[ps.compartment == "Tumour"]
    hgrid(ax, [-0.10, -0.05, 0])
    ax.plot(t.p5, t.score_no_p5, "o", color=RUST, ms=3.6, zorder=2)
    for _, r in t.iterrows():
        off = {"P2": (2, -8), "P7": (-11, -2)}.get(str(r.patient), (3, 3))
        ax.annotate(r.patient, (r.p5, r.score_no_p5), xytext=off, textcoords="offset points", fontsize=5.5, color=GREY)
    rho = t[["p5", "score_no_p5"]].corr(method="spearman").iloc[0, 1]
    ax.text(0.03, 0.95, f"$\\mathit{{n}}$ = {len(t)}    {RHO} = {rho:.2f}", transform=ax.transAxes, fontsize=6, va="top")
    pad = (t.p5.max() - t.p5.min()) * 0.1
    ax.set_xlim(t.p5.min() - pad, t.p5.max() + pad)
    ax.set_ylim(-0.115, 0.022)
    ax.set_yticks([-0.10, -0.05, 0])
    ax.set_yticklabels([num(v, 2) for v in (-0.10, -0.05, 0)])
    ax.set_xlabel("P5 percentile")
    ax.set_ylabel("Pseudobulk score (263 genes)")
    label(fig, xs[0] - 16, ys[1] - 7, "d")
    title(fig, xs[0], ys[1] - 5.6, "Proliferation within tumour cells")

    ax = add_ax(fig, xs[1] + 12, ys[1], pw + 4, ph)                          # e
    robustness_panel(ax, rob, "GSE242299", TEAL)
    label(fig, xs[1] - 16, ys[1] - 7, "e")
    title(fig, xs[1] - 11, ys[1] - 5.6, "Robustness of the contrast, GSE242299")
    save(fig, "ExtendedData_Fig1")


# ----------------------------------------------------------------------------- Extended Data Fig. 2
def ed_fig2():
    curves, ksum = read("Fig4b_Fig5d_ED_Fig2_km_curves.csv"), read("Fig4b_Fig5d_ED_Fig2_km_summary.csv")
    arms = [a for a in ARM_ORDER if ((ksum.trial == a[0]) & (ksum.arm == a[1])).any()]
    W, pw, ph = 183, 33, 27
    xs = [14, 59, 104, 149]
    ys = [9, 9 + ph + 22]
    fig = new_fig(W, ys[1] + ph + 12)
    for i, (trial, arm) in enumerate(arms):
        x, y = xs[i % 4], ys[i // 4]
        ax = add_ax(fig, x, y, pw - 3, ph)
        km_panel(ax, curves, ksum, trial, arm, 24, legend=(i == 0))
        label(fig, x - 13, y - 8, "abcdefgh"[i])
        title(fig, x - 8, y - 7.6, arm)
        fig.text((x - 8) / W, 1 - (y - 4.4) / fig._h, trial, fontsize=6, ha="left", va="top", color=GREY)
    save(fig, "ExtendedData_Fig2")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--journal", choices=("nature", "cancers"), default="nature",
                    help="nature: lower-case panel labels, Fig1 ... ExtendedData_Fig2 in figures/ (default). "
                         "cancers: capital panel labels, Figure_1 ... Figure_S2 in figures_cancers/, plus TIFF.")
    ap.add_argument("--out", help="output folder (overrides the default for the chosen journal)")
    args = ap.parse_args()
    if args.journal == "cancers":
        PANEL_UPPER, WRITE_TIFF = True, True
        FILE_NAMES = {**{f"Fig{i}": f"Figure_{i}" for i in range(1, 8)},
                      "ExtendedData_Fig1": "Figure_S1", "ExtendedData_Fig2": "Figure_S2"}
        OUT = os.path.join(ROOT, "figures_cancers")
    if args.out:
        OUT = os.path.abspath(args.out)
    os.makedirs(OUT, exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()
    fig6()
    fig7()
    ed_fig1()
    ed_fig2()
