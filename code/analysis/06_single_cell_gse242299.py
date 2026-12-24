#!/usr/bin/env python3
"""Pseudobulk scoring of the replication single-cell cohort (GEO GSE242299) and re-scoring of
both single-cell cohorts on their shared gene background.

Inputs  : data/derived/gse242299/all_cells.h5ad (decompressed author matrix),
          data/derived/sc159115_pseudobulk.parquet (from 04_single_cell_gse159115.py)
Outputs : data/derived/sc242299_patient_scores.csv   one row per patient and compartment
          data/derived/sc242299_equal_cells.csv      tumour-minus-immune with 100 cells per compartment
          data/derived/sc_common_background.csv      both cohorts on the shared background
          data/derived/sc242299_summary.json
Run     : python 06_single_cell_gse242299.py
"""
import json
import os
import sys
from itertools import permutations

import h5py
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.stats import rankdata, spearmanr, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER, P5_GENES, Hgnc, map_features_unique  # noqa: E402

MIN_CELLS, N_DRAW, N_REP, SEED = 20, 100, 100, 20261209


def read_list(name):
    return [g for g in open(os.path.join(DER, name)).read().split("\n") if g]


def exact_spearman_p(x, y):
    rx, ry = rankdata(x), rankdata(y)
    obs = abs(np.corrcoef(rx, ry)[0, 1])
    hits = total = 0
    for perm in permutations(range(len(ry))):
        total += 1
        hits += abs(np.corrcoef(rx, ry[list(perm)])[0, 1]) >= obs - 1e-12
    return hits / total


class Scorer:
    def __init__(self, genes, members):
        self.genes = pd.Index(genes)
        self.n = len(self.genes)
        mem = [g for g in members if g in self.genes]
        self.mi = self.genes.get_indexer(mem)
        self.mi_no_p5 = self.genes.get_indexer([g for g in mem if g not in P5_GENES])
        self.p5i = self.genes.get_indexer(P5_GENES)
        self.mk = self.genes.get_loc("MKI67")

    def __call__(self, vec):
        r = rankdata(vec, method="average")
        n = self.n
        pct = (r - 1) / (n - 1)
        return dict(score=(r[self.mi].mean() - (n + 1) / 2) / (n - len(self.mi)),
                    score_no_p5=(r[self.mi_no_p5].mean() - (n + 1) / 2) / (n - len(self.mi_no_p5)),
                    mki67_pct=pct[self.mk], p5=pct[self.p5i].mean())


def paired(d):
    d = d.dropna()
    p = wilcoxon(d, alternative="two-sided", mode="exact").pvalue
    return dict(n=int(len(d)), n_negative=int((d < 0).sum()), median=float(d.median()), min=float(d.min()),
                max=float(d.max()), wilcoxon_exact_p=float(p))


def main():
    hg = Hgnc()
    members, background = read_list("hif_members.txt"), read_list("background_genes.txt")
    f = h5py.File(os.path.join(DER, "gse242299", "all_cells.h5ad"), "r")
    obs = pd.read_csv(os.path.join(DER, "gse242299", "obs.csv"), index_col=0)
    x = sp.csr_matrix((f["X"]["data"][:], f["X"]["indices"][:], f["X"]["indptr"][:]),
                      shape=tuple(f["X"].attrs["shape"]))
    names = [v.decode() for v in f["var"]["_index"][:]]
    assert np.allclose(np.asarray(x.sum(axis=1)).ravel(), obs["total_counts"].values)
    tumour_tissue = (obs["tissue"] == "Tumor").values
    print(f"cells {x.shape[0]}; tumour-tissue cells {int(tumour_tissue.sum())}; libraries "
          f"{obs.loc[tumour_tissue, 'library_name'].nunique()}; patients {obs.loc[tumour_tissue, 'patient'].nunique()}; "
          f"tumour cells {int((tumour_tissue & (obs.broad_cell_type == 'Tumor').values).sum())}; "
          f"immune cells {int((tumour_tissue & (obs.broad_cell_type == 'Immune').values).sum())}")

    fmap = map_features_unique(names, hg, background)
    genes = np.array(sorted(fmap))
    gi = np.array([fmap[g] for g in genes])
    print(f"features {len(names)}; uniquely mapped background genes {len(genes)} of {len(background)}; members measured "
          f"{sum(g in set(genes) for g in members)} of {len(members)}; missing {sorted(set(members) - set(genes))}")
    xs = x[:, gi].tocsr()
    scorer = Scorer(genes, members)

    comp = {"Tumour": "Tumor", "Immune": "Immune"}
    pseudo, cells, rows = {}, {}, []
    for patient in sorted(obs.loc[tumour_tissue, "patient"].unique()):
        for lab, bt in comp.items():
            idx = np.where(tumour_tissue & (obs["patient"] == patient).values & (obs["broad_cell_type"] == bt).values)[0]
            cells[(patient, lab)] = idx
            vec = np.asarray(xs[idx].sum(axis=0)).ravel()
            pseudo[(patient, lab)] = vec
            row = dict(patient=patient, compartment=lab, n_cells=len(idx))
            if len(idx) >= MIN_CELLS:
                row.update(scorer(vec))
            rows.append(row)
    tab = pd.DataFrame(rows)
    tab.to_csv(os.path.join(DER, "sc242299_patient_scores.csv"), index=False)
    wide = tab.pivot(index="patient", columns="compartment", values="score")
    diff = wide["Tumour"] - wide["Immune"]
    summary = {"n_background_measured": int(len(genes)), "tumour_minus_immune": paired(diff),
               "positive_patients": list(diff[diff > 0].index)}
    print("tumour - immune:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in summary["tumour_minus_immune"].items()},
          "| positive:", summary["positive_patients"])

    rng = np.random.default_rng(SEED)
    eq = []
    for patient in wide.index:
        if min(len(cells[(patient, "Tumour")]), len(cells[(patient, "Immune")])) < N_DRAW:
            continue
        med = {}
        for lab in comp:
            idx = cells[(patient, lab)]
            draws = [scorer(np.asarray(xs[rng.choice(idx, N_DRAW, replace=False)].sum(axis=0)).ravel())["score"]
                     for _ in range(N_REP)]
            med[lab] = float(np.median(draws))
        eq.append(dict(patient=patient, all_cells=float(diff[patient]), equal_cells=med["Tumour"] - med["Immune"]))
    eq = pd.DataFrame(eq)
    eq.to_csv(os.path.join(DER, "sc242299_equal_cells.csv"), index=False)
    summary["equal_cells"] = dict(n=int(len(eq)), n_negative=int((eq.equal_cells < 0).sum()),
                                  median=float(eq.equal_cells.median()),
                                  not_eligible=sorted(set(wide.index) - set(eq.patient)))
    print("equal cells:", summary["equal_cells"])

    t = tab[tab.compartment == "Tumour"].set_index("patient")
    for a, b, lab in (("score", "mki67_pct", "score_vs_mki67"), ("score_no_p5", "p5", "score_no_p5_vs_p5")):
        rho = spearmanr(t[a], t[b]).correlation
        summary[lab] = dict(rho=float(rho), exact_p=float(exact_spearman_p(t[a].values, t[b].values)), n=int(len(t)))
        print(f"tumour cells {lab}: rho {rho:.3f}; exact P {summary[lab]['exact_p']:.3f}; n {len(t)}")

    # both cohorts on the background they share
    pb1 = pd.read_parquet(os.path.join(DER, "sc159115_pseudobulk.parquet"))
    common = sorted(set(pb1.index) & set(genes))
    sc_common = Scorer(common, members)
    pos2 = pd.Index(genes).get_indexer(common)
    out = []
    for donor in sorted({c.split("|")[0] for c in pb1.columns}):
        d = sc_common(pb1.loc[common, f"{donor}|Tumour"].values)["score"] - sc_common(pb1.loc[common, f"{donor}|Immune"].values)["score"]
        out.append(dict(cohort="GSE159115", patient=donor, tumour_minus_immune=d))
    for patient in wide.index:
        d = sc_common(pseudo[(patient, "Tumour")][pos2])["score"] - sc_common(pseudo[(patient, "Immune")][pos2])["score"]
        out.append(dict(cohort="GSE242299", patient=patient, tumour_minus_immune=d))
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(DER, "sc_common_background.csv"), index=False)
    summary["common_background"] = {"n_genes": len(common)}
    for cohort, g in out.groupby("cohort"):
        summary["common_background"][cohort] = paired(g["tumour_minus_immune"])
        print(f"common background ({len(common)} genes) {cohort}: median {g.tumour_minus_immune.median():+.4f}; "
              f"exact P {summary['common_background'][cohort]['wilcoxon_exact_p']:.4f}")
    json.dump(summary, open(os.path.join(DER, "sc242299_summary.json"), "w"), indent=1)
    print("draft: 7/8 negative, median -0.0441 (range -0.0869 to +0.0264), P 0.0156; platform genes 18,384; equal cells 6/6, "
          "median -0.0344; rho 0.810 (MKI67), 0.429 (P5, P 0.299); common background 18,359 genes: -0.0691 (P 0.0156), "
          "-0.0441 (P 0.0234)")


if __name__ == "__main__":
    main()
