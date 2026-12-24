#!/usr/bin/env python3
"""Pseudobulk scoring of the discovery single-cell cohort (GEO GSE159115).

Inputs  : data/raw/gse159115/GSE159115_ccRCC_anno.csv.gz, the per-sample 10x h5 files unpacked
          into data/derived/gse159115_raw/, and the frozen gene set and background
Outputs : data/derived/sc159115_lineage_scores.csv   one row per donor and lineage
          data/derived/sc159115_composition.csv      cells per donor and lineage
          data/derived/sc159115_equal_cells.csv      tumour-minus-immune with 100 cells per lineage
          data/derived/sc159115_summary.json
          data/derived/sc159115_pseudobulk.parquet   summed UMIs per donor and lineage
Run     : python 04_single_cell_gse159115.py
"""
import glob
import json
import os
import sys

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata, spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER, P5_GENES, RAW, Hgnc, map_features_unique  # noqa: E402

LINEAGE = {"Tumor": "Tumour",
           "Macro": "Immune", "Macro_MKI67": "Immune", "Tcell": "Immune", "Tcell_CD8": "Immune",
           "Plasma": "Immune", "Bcell": "Immune", "Mast": "Immune",
           "Endo_PLVAP": "Endothelial", "Endo_ACKR1": "Endothelial",
           "vSMC": "Mural", "Peri": "Mural", "ua": "Unassigned"}
ORDER = ["Tumour", "Immune", "Endothelial", "Mural"]
MIN_CELLS, N_DRAW, N_REP, SEED = 20, 100, 100, 20261209


def read_10x(path):
    with h5py.File(path, "r") as f:
        g = f[list(f.keys())[0]]
        shape = tuple(g["shape"][:])
        m = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=shape)
        names = g["gene_names"][:] if "gene_names" in g else g["features"]["name"][:]
        barcodes = g["barcodes"][:]
    return m, [x.decode() for x in names], [x.decode() for x in barcodes]


def read_list(name):
    return [g for g in open(os.path.join(DER, name)).read().split("\n") if g]


def exact_spearman_p(x, y):
    """Two-sided exact permutation P value for Spearman's rho (all n! orderings)."""
    from itertools import permutations
    rx, ry = rankdata(x), rankdata(y)
    obs = abs(np.corrcoef(rx, ry)[0, 1])
    hits = total = 0
    for perm in permutations(range(len(ry))):
        total += 1
        if abs(np.corrcoef(rx, ry[list(perm)])[0, 1]) >= obs - 1e-12:
            hits += 1
    return hits / total


def main():
    hg = Hgnc()
    members, background = read_list("hif_members.txt"), read_list("background_genes.txt")
    anno = pd.read_csv(os.path.join(RAW, "gse159115", "GSE159115_ccRCC_anno.csv.gz"))
    anno["lineage"] = anno["anno"].map(LINEAGE)
    assert anno["lineage"].notna().all()
    print(f"annotated barcodes {len(anno)}; assigned {int((anno.lineage != 'Unassigned').sum())}; "
          f"tumour cells {int((anno.lineage == 'Tumour').sum())}; donors {anno.patient.nunique()}")

    files = {os.path.basename(p).split("_filtered")[0].split("_", 1)[1]: p
             for p in glob.glob(os.path.join(DER, "gse159115_raw", "*.h5"))}
    gene_index = None
    pseudo, cells, umi_ok, per_cell = {}, {}, True, {}
    for sample, a in anno.groupby("sample"):
        m, names, barcodes = read_10x(files[sample])
        if gene_index is None:
            fmap = map_features_unique(names, hg, background)
            genes = np.array(sorted(fmap))
            gene_index = np.array([fmap[g] for g in genes])
            print(f"10x features {len(names)}; uniquely mapped background genes {len(genes)} of {len(background)}; "
                  f"members measured {sum(g in set(genes) for g in members)} of {len(members)}; "
                  f"missing members {sorted(set(members) - set(genes))}")
        pos = {b: i for i, b in enumerate(barcodes)}
        idx = np.array([pos[c.split("_")[-1]] for c in a["cell"]])
        sub = m[:, idx]
        umi_ok &= bool(np.array_equal(np.asarray(sub.sum(axis=0)).ravel().astype(int), a["total_UMI"].values.astype(int)))
        sub = sub[gene_index, :].tocsc()
        donor = a["patient"].iloc[0]
        for lin, aa in a.groupby("lineage"):
            cols = np.where((a["lineage"] == lin).values)[0]
            cells[(donor, lin)] = len(cols)
            pseudo[(donor, lin)] = np.asarray(sub[:, cols].sum(axis=1)).ravel()
            per_cell[(donor, lin)] = sub[:, cols]
    print("per-cell UMI totals identical to the authors' table:", umi_ok)

    genes = pd.Index(genes)
    pb = pd.DataFrame({f"{d}|{l}": v for (d, l), v in pseudo.items()}, index=genes)
    pb.to_parquet(os.path.join(DER, "sc159115_pseudobulk.parquet"))   # summed UMIs, genes x donor|lineage
    mem = [g for g in members if g in genes]
    mem_no_p5 = [g for g in mem if g not in P5_GENES]
    mi, mi_no_p5 = genes.get_indexer(mem), genes.get_indexer(mem_no_p5)
    p5i, mk = genes.get_indexer(P5_GENES), genes.get_loc("MKI67")
    n = len(genes)

    def scores(vec):
        r = rankdata(vec, method="average")
        pct = (r - 1) / (n - 1)
        return dict(score=(r[mi].mean() - (n + 1) / 2) / (n - len(mi)),
                    score_no_p5=(r[mi_no_p5].mean() - (n + 1) / 2) / (n - len(mi_no_p5)),
                    mki67_pct=pct[mk], p5=pct[p5i].mean())

    rows = []
    for (donor, lin), vec in pseudo.items():
        row = dict(donor=donor, lineage=lin, n_cells=cells[(donor, lin)])
        if lin != "Unassigned" and cells[(donor, lin)] >= MIN_CELLS:
            row.update(scores(vec))
        rows.append(row)
    tab = pd.DataFrame(rows).sort_values(["donor", "lineage"])
    tab.to_csv(os.path.join(DER, "sc159115_lineage_scores.csv"), index=False)
    comp = tab.pivot(index="donor", columns="lineage", values="n_cells").fillna(0).astype(int)
    comp.to_csv(os.path.join(DER, "sc159115_composition.csv"))

    wide = tab.pivot(index="donor", columns="lineage", values="score")
    summary = {"n_background_measured": int(n), "n_members_measured": len(mem)}
    for other in ("Immune", "Endothelial", "Mural"):
        d = (wide["Tumour"] - wide[other]).dropna()
        p = wilcoxon(d, alternative="two-sided", mode="exact").pvalue if len(d) > 1 else float("nan")
        summary[f"tumour_minus_{other.lower()}"] = dict(n=int(len(d)), n_negative=int((d < 0).sum()),
                                                        median=float(d.median()), min=float(d.min()),
                                                        max=float(d.max()), wilcoxon_exact_p=float(p))
        print(f"tumour - {other:11s}: n {len(d)}; negative {int((d < 0).sum())}; median {d.median():+.4f}; "
              f"range {d.min():+.4f} to {d.max():+.4f}; exact P {p:.4f}")

    rng = np.random.default_rng(SEED)
    eq = []
    for donor in wide.index:
        if min(cells.get((donor, "Tumour"), 0), cells.get((donor, "Immune"), 0)) < N_DRAW:
            continue
        med = {}
        for lin in ("Tumour", "Immune"):
            mat = per_cell[(donor, lin)]
            draws = [scores(np.asarray(mat[:, rng.choice(mat.shape[1], N_DRAW, replace=False)].sum(axis=1)).ravel())["score"]
                     for _ in range(N_REP)]
            med[lin] = float(np.median(draws))
        eq.append(dict(donor=donor, all_cells=float(wide.loc[donor, "Tumour"] - wide.loc[donor, "Immune"]),
                       equal_cells=med["Tumour"] - med["Immune"]))
    eq = pd.DataFrame(eq)
    eq.to_csv(os.path.join(DER, "sc159115_equal_cells.csv"), index=False)
    summary["equal_cells"] = dict(n=int(len(eq)), n_negative=int((eq.equal_cells < 0).sum()),
                                  median=float(eq.equal_cells.median()))
    print(f"equal cells: n {len(eq)}; negative {int((eq.equal_cells < 0).sum())}; median {eq.equal_cells.median():+.4f}")

    t = tab[tab.lineage == "Tumour"].set_index("donor")
    for a, b, lab in (("score", "mki67_pct", "score_vs_mki67"), ("score_no_p5", "p5", "score_no_p5_vs_p5")):
        rho = spearmanr(t[a], t[b]).correlation
        p = exact_spearman_p(t[a].values, t[b].values)
        summary[lab] = dict(rho=float(rho), exact_p=float(p), n=int(len(t)))
        print(f"tumour cells {lab}: rho {rho:.3f}; exact P {p:.3f}; n {len(t)}")
    json.dump(summary, open(os.path.join(DER, "sc159115_summary.json"), "w"), indent=1)
    print("draft: tumour-immune 7/7, median -0.0692 (range -0.0856 to -0.0224), P 0.0156; equal cells -0.0526; "
          "mural +0.0484; endothelial n 6, +0.0054, P 0.156; rho 0.750 (MKI67) and 0.786 (P5, P 0.048)")


if __name__ == "__main__":
    main()
