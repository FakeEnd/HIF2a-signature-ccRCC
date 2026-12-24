#!/usr/bin/env python3
"""Robustness of the tumour-versus-immune contrast in the two single-cell cohorts.

1. Lineage breakdown    : tumour cells against myeloid and against lymphoid cells separately
2. Proliferation removed: the same contrasts with the 263-gene score (five P5 genes removed)
3. Depth matching       : both pseudobulk profiles of a donor thinned to the same number of UMIs
                          (binomial thinning, median of 50 repeats)
4. Specificity          : 1,000 random gene sets of the same size, matched to the members on
                          decile of pooled pseudobulk abundance; is the median tumour-minus-immune
                          difference of the pharmacological gene set unusual among them?

Outputs : data/derived/sc_robustness_contrasts.csv, sc_robustness_null.csv, sc_robustness_summary.csv
Run     : python 13_single_cell_robustness.py
"""
import glob
import os
import sys
import tarfile

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER, P5_GENES, RAW, Hgnc, map_features_unique  # noqa: E402

N_NULL, N_THIN, SEED, MIN_CELLS = 1000, 50, 20261209, 20
LYMPHOID_159 = {"Tcell", "Tcell_CD8", "Bcell", "Plasma"}
MYELOID_159 = {"Macro", "Macro_MKI67", "Mast"}


def read_list(name):
    return [g for g in open(os.path.join(DER, name)).read().split("\n") if g]


def load_159115(hg, background):
    """Pseudobulk UMI vectors per donor for tumour, immune, myeloid and lymphoid cells."""
    raw_dir = os.path.join(DER, "gse159115_raw")
    if not glob.glob(os.path.join(raw_dir, "*.h5")):
        os.makedirs(raw_dir, exist_ok=True)
        with tarfile.open(os.path.join(RAW, "gse159115", "GSE159115_RAW.tar")) as t:
            for m in t.getmembers():
                if m.isfile() and os.path.basename(m.name) == m.name:
                    with t.extractfile(m) as src, open(os.path.join(raw_dir, m.name), "wb") as fh:
                        fh.write(src.read())
    anno = pd.read_csv(os.path.join(RAW, "gse159115", "GSE159115_ccRCC_anno.csv.gz"))
    files = {os.path.basename(p).split("_filtered")[0].split("_", 1)[1]: p for p in glob.glob(os.path.join(raw_dir, "*.h5"))}
    groups = {"Tumour": lambda a: a == "Tumor", "Immune": lambda a: a.isin(LYMPHOID_159 | MYELOID_159),
              "Myeloid": lambda a: a.isin(MYELOID_159), "Lymphoid": lambda a: a.isin(LYMPHOID_159)}
    genes, gi, out, cells = None, None, {}, {}
    for sample, a in anno.groupby("sample"):
        with h5py.File(files[sample], "r") as f:
            g = f[list(f.keys())[0]]
            m = sp.csc_matrix((g["data"][:], g["indices"][:], g["indptr"][:]), shape=tuple(g["shape"][:]))
            names = [x.decode() for x in g["gene_names"][:]]
            barcodes = [x.decode() for x in g["barcodes"][:]]
        if genes is None:
            fmap = map_features_unique(names, hg, background)
            genes = np.array(sorted(fmap))
            gi = np.array([fmap[x] for x in genes])
        pos = {b: i for i, b in enumerate(barcodes)}
        sub = m[:, np.array([pos[c.split("_")[-1]] for c in a["cell"]])][gi, :].tocsc()
        donor = a["patient"].iloc[0]
        for lab, fn in groups.items():
            sel = fn(a["anno"]).values
            cells[(donor, lab)] = int(sel.sum())
            out[(donor, lab)] = np.asarray(sub[:, np.where(sel)[0]].sum(axis=1)).ravel()
    return genes, out, cells


def load_242299(hg, background):
    f = h5py.File(os.path.join(DER, "gse242299", "all_cells.h5ad"), "r")
    obs = pd.read_csv(os.path.join(DER, "gse242299", "obs.csv"), index_col=0)
    x = sp.csr_matrix((f["X"]["data"][:], f["X"]["indices"][:], f["X"]["indptr"][:]), shape=tuple(f["X"].attrs["shape"]))
    names = [v.decode() for v in f["var"]["_index"][:]]
    fmap = map_features_unique(names, hg, background)
    genes = np.array(sorted(fmap))
    xs = x[:, np.array([fmap[g] for g in genes])].tocsr()
    tum = (obs["tissue"] == "Tumor").values
    groups = {"Tumour": (obs["broad_cell_type"] == "Tumor").values, "Immune": (obs["broad_cell_type"] == "Immune").values,
              "Myeloid": (obs["cell_group"] == "Myeloid cells").values, "Lymphoid": (obs["cell_group"] == "Lymphoid cells").values}
    out, cells = {}, {}
    for patient in sorted(obs.loc[tum, "patient"].unique()):
        pm = tum & (obs["patient"] == patient).values
        for lab, sel in groups.items():
            idx = np.where(pm & sel)[0]
            cells[(patient, lab)] = len(idx)
            out[(patient, lab)] = np.asarray(xs[idx].sum(axis=0)).ravel()
    return genes, out, cells


def centred(ranks, idx, n):
    return (ranks[idx].mean() - (n + 1) / 2) / (n - len(idx))


def paired(d):
    d = np.asarray(d, float)
    p = wilcoxon(d, mode="exact").pvalue if len(d) > 1 else np.nan
    return dict(n=len(d), n_negative=int((d < 0).sum()), median=float(np.median(d)), wilcoxon_exact_p=float(p))


def main():
    hg = Hgnc()
    members, background = read_list("hif_members.txt"), read_list("background_genes.txt")
    rng = np.random.default_rng(SEED)
    contrasts, nulls, summary = [], [], []
    for cohort, loader in (("GSE159115", load_159115), ("GSE242299", load_242299)):
        genes, pb, cells = loader(hg, background)
        gidx = pd.Index(genes)
        n = len(genes)
        mi = gidx.get_indexer([g for g in members if g in gidx])
        mi263 = gidx.get_indexer([g for g in members if g in gidx and g not in P5_GENES])
        donors = sorted({d for d, _ in pb})
        ranks = {k: rankdata(v) for k, v in pb.items()}

        for other in ("Immune", "Myeloid", "Lymphoid"):
            for lab, idx in (("268-gene score", mi), ("263-gene score, P5 genes removed", mi263)):
                d = {dn: centred(ranks[(dn, "Tumour")], idx, n) - centred(ranks[(dn, other)], idx, n)
                     for dn in donors if min(cells[(dn, "Tumour")], cells[(dn, other)]) >= MIN_CELLS}
                for dn, v in d.items():
                    contrasts.append(dict(cohort=cohort, donor=dn, comparator=other, analysis=lab, tumour_minus_comparator=v,
                                          tumour_cells=cells[(dn, "Tumour")], comparator_cells=cells[(dn, other)]))
                summary.append(dict(cohort=cohort, comparator=other, analysis=lab, **paired(list(d.values()))))

        # depth matching by binomial thinning
        d = {}
        for dn in donors:
            if min(cells[(dn, "Tumour")], cells[(dn, "Immune")]) < MIN_CELLS:
                continue
            t, i = pb[(dn, "Tumour")].astype(np.int64), pb[(dn, "Immune")].astype(np.int64)
            target = min(t.sum(), i.sum())
            vals = []
            for _ in range(N_THIN):
                tt = rng.binomial(t, target / t.sum()) if t.sum() > target else t
                ii = rng.binomial(i, target / i.sum()) if i.sum() > target else i
                vals.append(centred(rankdata(tt), mi, n) - centred(rankdata(ii), mi, n))
            d[dn] = float(np.median(vals))
            contrasts.append(dict(cohort=cohort, donor=dn, comparator="Immune", analysis="268-gene score, equal UMI depth",
                                  tumour_minus_comparator=d[dn], tumour_cells=cells[(dn, "Tumour")],
                                  comparator_cells=cells[(dn, "Immune")]))
        summary.append(dict(cohort=cohort, comparator="Immune", analysis="268-gene score, equal UMI depth", **paired(list(d.values()))))

        # abundance-matched random gene sets
        use = [dn for dn in donors if min(cells[(dn, "Tumour")], cells[(dn, "Immune")]) >= MIN_CELLS]
        pooled = sum(pb[(dn, c)] for dn in use for c in ("Tumour", "Immune"))
        dec = np.minimum((rankdata(pooled) - 1) * 10 // n, 9).astype(int)
        is_member = np.zeros(n, bool)
        is_member[mi] = True
        need = np.bincount(dec[mi], minlength=10)
        pools = {k: np.where((dec == k) & ~is_member)[0] for k in range(10)}
        rt = np.column_stack([ranks[(dn, "Tumour")] for dn in use])
        ri = np.column_stack([ranks[(dn, "Immune")] for dn in use])
        diff = rt - ri
        obs_med = float(np.median(diff[mi].mean(0) / (n - len(mi))))
        null_med = np.empty(N_NULL)
        for s in range(N_NULL):
            idx = np.concatenate([rng.choice(pools[k], need[k], replace=False) for k in range(10) if need[k]])
            null_med[s] = np.median(diff[idx].mean(0) / (n - len(idx)))
        nulls.append(pd.DataFrame({"cohort": cohort, "set": np.arange(N_NULL), "median_tumour_minus_immune": null_med}))
        summary.append(dict(cohort=cohort, comparator="Immune", analysis="abundance-matched random gene sets",
                            n=len(use), median=obs_med, null_mean=float(null_med.mean()), null_sd=float(null_med.std(ddof=1)),
                            null_sets_at_or_below_observed=int((null_med <= obs_med).sum()), n_null_sets=N_NULL))
    pd.DataFrame(contrasts).to_csv(os.path.join(DER, "sc_robustness_contrasts.csv"), index=False)
    pd.concat(nulls).to_csv(os.path.join(DER, "sc_robustness_null.csv"), index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(DER, "sc_robustness_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summary.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
