#!/usr/bin/env python3
"""Score the sunitinib-treated patients of the three bulk cohorts.

Outputs : data/derived/bulk_scores.csv   one row per patient: cohort, PFS, event, HIF269 (raw and
                                          on the JAVELIN reference scale), MKI67, P5, EPAS1 and
                                          the two reference programmes
          data/derived/bulk_reference.json  reference mean and s.d. and basic counts
Run     : python 03_bulk_scores.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import (ANGIO_GENES, DER, P5_GENES, RAW, REF_MEAN_DRAFT, REF_SD_DRAFT,  # noqa: E402
                        TEFF_GENES)


def read_list(name):
    return [g for g in open(os.path.join(DER, name)).read().split("\n") if g]


def clinical():
    out = {}
    j = pd.read_csv(os.path.join(DER, "javelin_clinical.tsv"), sep="\t")
    j = j[j["TRT01P"] == "Sunitinib"].dropna(subset=["PFS_P", "PFS_P_CNSR"])
    out["JAVELIN"] = pd.DataFrame({"pfs_months": j["PFS_P"].astype(float).values,
                                   "event": (j["PFS_P_CNSR"].astype(float) == 0).astype(int).values},
                                  index=j["ID"].astype(str))
    p = pd.read_csv(os.path.join(RAW, "immotion150", "data_clinical_patient.txt"), sep="\t", comment="#")
    s = pd.read_csv(os.path.join(RAW, "immotion150", "data_clinical_sample.txt"), sep="\t", comment="#")
    m = s.merge(p, on="PATIENT_ID")
    m = m[m["NON_ICI_RX"] == "Sunitinib"].dropna(subset=["PFS_MONTHS", "PFS_STATUS"])
    out["IMmotion150"] = pd.DataFrame({"pfs_months": m["PFS_MONTHS"].astype(float).values,
                                       "event": m["PFS_STATUS"].astype(str).str.startswith("1").astype(int).values},
                                      index=m["SAMPLE_ID"].astype(str))
    b_path = os.path.join(DER, "beuselinck_clinical.csv")
    if os.path.exists(b_path):
        out["Beuselinck"] = pd.read_csv(b_path, index_col=0)
    return out


def score_table(expr, members, background, extra_background=()):
    bg = expr.loc[background]
    ranks = bg.rank(axis=0, method="average")
    n = len(background)

    def centred(genes, r=ranks, size=n):
        genes = [g for g in genes if g in r.index]
        return (r.loc[genes].mean(axis=0) - (size + 1) / 2) / (size - len(genes))

    pct = (ranks - 1) / (n - 1)
    out = pd.DataFrame(index=expr.columns)
    out["hif_raw"] = centred(members)
    out["hif_raw_no_mki67"] = centred([g for g in members if g != "MKI67"])
    out["hif_raw_no_p5"] = centred([g for g in members if g not in P5_GENES])
    out["mki67_pct"] = pct.loc["MKI67"]
    out["p5"] = pct.loc[P5_GENES].mean(axis=0)
    out["epas1_pct"] = pct.loc["EPAS1"]
    out["teff"] = centred(TEFF_GENES)
    # angiogenesis: the draft keeps PECAM1 in the background for this score only
    extra = [g for g in extra_background if g in expr.index and g not in bg.index]
    if extra:
        bg2 = expr.loc[list(background) + extra]
        out["angio"] = centred(ANGIO_GENES, bg2.rank(axis=0, method="average"), len(bg2))
    else:
        out["angio"] = centred(ANGIO_GENES)
    out["n_angio_genes"] = sum(g in (list(background) + extra) for g in ANGIO_GENES)
    return out


def main():
    members = read_list("hif_members.txt")
    background = read_list("background_genes.txt")
    print(f"members {len(members)}; background {len(background)}; PECAM1 in background: {'PECAM1' in background}")
    clin = clinical()
    tables = []
    for cohort, c in clin.items():
        expr = pd.read_parquet(os.path.join(DER, f"{cohort.lower()}_expr.parquet"))
        ids = [i for i in c.index if i in expr.columns]
        sc = score_table(expr[ids], members, background, extra_background=["PECAM1"])
        sc = sc.join(c.loc[ids])
        sc.insert(0, "cohort", cohort)
        print(f"{cohort:12s} patients {len(sc):4d}; PFS events {int(sc['event'].sum()):4d}")
        tables.append(sc)
    allsc = pd.concat(tables)
    ref = allsc.loc[allsc["cohort"] == "JAVELIN", "hif_raw"]
    mean, sd = float(ref.mean()), float(ref.std(ddof=1))
    print(f"reference mean {mean:.8f} (draft {REF_MEAN_DRAFT}); s.d. {sd:.8f} (draft {REF_SD_DRAFT})")
    for col in ("hif_raw", "hif_raw_no_mki67", "hif_raw_no_p5"):
        allsc[col.replace("_raw", "_z")] = (allsc[col] - mean) / sd
    allsc.index.name = "patient"
    allsc.to_csv(os.path.join(DER, "bulk_scores.csv"))
    json.dump({"reference_mean": mean, "reference_sd": sd, "n_members": len(members),
               "n_background": len(background)}, open(os.path.join(DER, "bulk_reference.json"), "w"), indent=1)
    from scipy.stats import spearmanr
    print("Spearman with HIF269 (draft: MKI67 .879/.833/.820; without MKI67 .877/.831/.820; P5 .930/.893/.936; "
          "EPAS1 -.417/-.251/-.293; angio -.33/-.12/-.31; Teff .27/.29/.13)")
    for cohort, g in allsc.groupby("cohort", sort=False):
        r = lambda a, b: spearmanr(g[a], g[b]).correlation
        print(f"  {cohort:12s} MKI67 {r('hif_raw','mki67_pct'):.3f} | noMKI67 {r('hif_raw_no_mki67','mki67_pct'):.3f} | "
              f"P5 {r('hif_raw','p5'):.3f} | EPAS1 {r('hif_raw','epas1_pct'):.3f} | angio {r('hif_raw','angio'):.2f} | "
              f"Teff {r('hif_raw','teff'):.2f} | median MKI67 pct {g['mki67_pct'].median():.3f}")


if __name__ == "__main__":
    main()
