#!/usr/bin/env python3
"""Which members of the signature carry the association with PFS?

1. For every background gene, the Spearman correlation with MKI67 across the JAVELIN Renal 101
   sunitinib patients; members are compared with the rest of the background.
2. The 268 members other than MKI67 are split into thirds by that correlation (defined from
   expression only, in JAVELIN). Each third is scored like the full signature and standardized
   to the JAVELIN sunitinib reference.
3. Cox models for PFS with each sub-score alone and adjusted for MKI67, in every treatment arm,
   pooled by fixed-effect inverse-variance weighting.

Outputs : data/derived/composition_gene_correlations.csv, composition_subscores.csv,
          composition_cox.csv, composition_pooled.csv, composition_summary.json
Run     : python 14_signature_composition.py
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import chi2, mannwhitneyu, norm, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER  # noqa: E402

warnings.filterwarnings("ignore")
THIRDS = ["Lowest third", "Middle third", "Highest third"]


def read_list(name):
    return [g for g in open(os.path.join(DER, name)).read().split("\n") if g]


def main():
    members, background = read_list("hif_members.txt"), read_list("background_genes.txt")
    bg = pd.Index(background)
    sc = pd.read_csv(os.path.join(DER, "bulk_scores.csv"), index_col=0)
    ids = sc.index[sc.cohort == "JAVELIN"]
    ej = pd.read_parquet(os.path.join(DER, "javelin_expr.parquet")).loc[background, ids]
    rk = ej.rank(axis=1).values
    rk = rk - rk.mean(1, keepdims=True)
    mk = rk[bg.get_loc("MKI67")]
    den = np.sqrt((rk ** 2).sum(1) * (mk ** 2).sum())
    rho = pd.Series(np.divide(rk @ mk, den, out=np.zeros(len(bg)), where=den > 0), index=bg)
    target = [g for g in members if g != "MKI67"]
    genes = pd.DataFrame({"gene": bg, "rho_with_mki67_javelin": rho.values, "member": bg.isin(members)})
    cut = rho[target].quantile([1 / 3, 2 / 3]).values
    genes["third"] = ""
    genes.loc[genes.gene.isin(target), "third"] = pd.cut(rho[target], [-2, cut[0], cut[1], 2], labels=THIRDS).astype(str).values
    genes.to_csv(os.path.join(DER, "composition_gene_correlations.csv"), index=False)
    non = rho[~bg.isin(members)]
    summary = {"members_median_rho": float(rho[target].median()), "background_median_rho": float(non.median()),
               "members_above_0.3": int((rho[target] > 0.3).sum()), "members_above_0.5": int((rho[target] > 0.5).sum()),
               "n_members_excl_mki67": len(target),
               "background_fraction_above_0.3": float((non > 0.3).mean()), "background_fraction_above_0.5": float((non > 0.5).mean()),
               "background_p90_rho": float(non.quantile(0.9)),
               "members_above_background_p90": int((rho[target] > non.quantile(0.9)).sum()),
               "mannwhitney_p": float(mannwhitneyu(rho[target], non, alternative="two-sided").pvalue),
               "third_cutoffs": [float(c) for c in cut],
               "third_median_rho": {t: float(rho[genes.loc[genes.third == t, "gene"]].median()) for t in THIRDS},
               "third_sizes": {t: int((genes.third == t).sum()) for t in THIRDS}}

    # sub-scores in every arm
    arms = pd.read_csv(os.path.join(DER, "all_arms_scores.csv"), index_col=0)
    beu = sc[sc.cohort == "Beuselinck"].assign(trial="Beuselinck", arm="Sunitinib")
    meta = pd.concat([arms[["trial", "arm", "pfs_months", "event", "mki67_pct", "hif_z"]],
                      beu[["trial", "arm", "pfs_months", "event", "mki67_pct", "hif_z"]]])
    n = len(bg)
    sub = []
    for name in ("javelin", "immotion150", "checkmate", "beuselinck"):
        expr = pd.read_parquet(os.path.join(DER, f"{name}_expr.parquet"))
        cols = [c for c in expr.columns if c in meta.index]
        ranks = expr.loc[background, cols].rank(axis=0, method="average")
        out = pd.DataFrame(index=cols)
        for t in THIRDS:
            g = genes.loc[genes.third == t, "gene"].values
            out[t] = (ranks.loc[g].mean(axis=0) - (n + 1) / 2) / (n - len(g))
        sub.append(out)
    sub = pd.concat(sub)
    ref = sub.loc[ids]
    z = (sub - ref.mean()) / ref.std(ddof=1)
    data = meta.join(z)
    data.index.name = "patient"
    data.to_csv(os.path.join(DER, "composition_subscores.csv"))
    summary["subscore_rho_with_mki67_javelin"] = {t: float(spearmanr(data.loc[ids, t], data.loc[ids, "mki67_pct"]).correlation) for t in THIRDS}
    summary["subscore_rho_with_each_other_javelin"] = {f"{a} vs {b}": float(spearmanr(data.loc[ids, a], data.loc[ids, b]).correlation)
                                                       for i, a in enumerate(THIRDS) for b in THIRDS[i + 1:]}

    rows = []
    for (trial, arm), d in data.groupby(["trial", "arm"], sort=False):
        for t in THIRDS:
            for label, adj in (("alone", []), ("adjusted for MKI67", ["mki67_pct"])):
                full = CoxPHFitter().fit(d[["pfs_months", "event", t] + adj], "pfs_months", "event")
                b, se = full.params_[t], full.standard_errors_[t]
                rows.append(dict(trial=trial, arm=arm, third=t, model=label, patients=len(d), events=int(d.event.sum()),
                                 log_hr=b, se=se, hr=np.exp(b), ci_low=np.exp(b - 1.959964 * se), ci_high=np.exp(b + 1.959964 * se)))
        # all three thirds together with MKI67
        full = CoxPHFitter().fit(d[["pfs_months", "event", "mki67_pct"] + THIRDS], "pfs_months", "event")
        for t in THIRDS:
            b, se = full.params_[t], full.standard_errors_[t]
            rows.append(dict(trial=trial, arm=arm, third=t, model="all thirds and MKI67", patients=len(d), events=int(d.event.sum()),
                             log_hr=b, se=se, hr=np.exp(b), ci_low=np.exp(b - 1.959964 * se), ci_high=np.exp(b + 1.959964 * se)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(DER, "composition_cox.csv"), index=False)
    pooled = []
    for (t, m), g in res.groupby(["third", "model"], sort=False):
        w = 1 / g.se ** 2
        b = (w * g.log_hr).sum() / w.sum()
        se = 1 / np.sqrt(w.sum())
        q = (w * (g.log_hr - b) ** 2).sum()
        pooled.append(dict(third=t, model=m, arms=len(g), patients=int(g.patients.sum()), events=int(g.events.sum()),
                           hr=np.exp(b), ci_low=np.exp(b - 1.959964 * se), ci_high=np.exp(b + 1.959964 * se),
                           p=2 * norm.sf(abs(b / se)), cochran_q=q, q_p=chi2.sf(q, len(g) - 1)))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(os.path.join(DER, "composition_pooled.csv"), index=False)
    json.dump(summary, open(os.path.join(DER, "composition_summary.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    print(json.dumps(summary, indent=1))
    print(pooled.round(3).to_string(index=False))
    js = res[(res.trial == "JAVELIN Renal 101") & (res.arm == "Sunitinib")]
    print(js[["third", "model", "hr", "ci_low", "ci_high"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
