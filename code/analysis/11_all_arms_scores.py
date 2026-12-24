#!/usr/bin/env python3
"""Score every treatment arm with expression and PFS in the three randomized trials on disk.

JAVELIN Renal 101 : sunitinib; avelumab + axitinib
IMmotion150       : sunitinib; atezolizumab + bevacizumab; atezolizumab
CheckMate         : everolimus and nivolumab (CM-025, randomized); nivolumab (CM-010, CM-009)
The score uses the frozen 269 members, the frozen background and the JAVELIN sunitinib
reference mean and s.d.; nothing is re-estimated.

Output : data/derived/all_arms_scores.csv
Run    : python 11_all_arms_scores.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER, RAW, score_table  # noqa: E402


def read_list(name):
    return [g for g in open(os.path.join(DER, name)).read().split("\n") if g]


def main():
    members, background = read_list("hif_members.txt"), read_list("background_genes.txt")
    ref = json.load(open(os.path.join(DER, "bulk_reference.json")))
    tables = []

    j = pd.read_csv(os.path.join(DER, "javelin_clinical.tsv"), sep="\t").dropna(subset=["PFS_P", "PFS_P_CNSR"])
    cj = pd.DataFrame({"trial": "JAVELIN Renal 101", "arm": j["TRT01P"].replace({"Avelumab+Axitinib": "Avelumab + axitinib"}).values,
                       "pfs_months": j["PFS_P"].astype(float).values,
                       "event": (j["PFS_P_CNSR"].astype(float) == 0).astype(int).values}, index=j["ID"].astype(str))
    tables.append(("javelin", cj))

    p = pd.read_csv(os.path.join(RAW, "immotion150", "data_clinical_patient.txt"), sep="\t", comment="#")
    s = pd.read_csv(os.path.join(RAW, "immotion150", "data_clinical_sample.txt"), sep="\t", comment="#")
    m = s.merge(p, on="PATIENT_ID").dropna(subset=["PFS_MONTHS", "PFS_STATUS"])
    arm = np.where(m["NON_ICI_RX"] == "Sunitinib", "Sunitinib",
                   np.where(m["NON_ICI_RX"] == "Bevacizumab", "Atezolizumab + bevacizumab", "Atezolizumab"))
    ci = pd.DataFrame({"trial": "IMmotion150", "arm": arm, "pfs_months": m["PFS_MONTHS"].astype(float).values,
                       "event": m["PFS_STATUS"].astype(str).str.startswith("1").astype(int).values},
                      index=m["SAMPLE_ID"].astype(str))
    tables.append(("immotion150", ci))

    c = pd.read_csv(os.path.join(DER, "checkmate_clinical.tsv"), sep="\t", dtype=str)
    c = c[c["RNA_ID"].notna() & (c["RNA_ID"] != "NA")].copy()
    num = lambda col: pd.to_numeric(c[col], errors="coerce")
    risk = lambda col: c[col].where(c[col].isin(["FAVORABLE", "INTERMEDIATE", "POOR"])).str.capitalize()
    cc = pd.DataFrame({"trial": "CheckMate " + c["Cohort"].str.replace("CM-", "").values,
                       "arm": c["Arm"].str.capitalize().values, "pfs_months": num("PFS").values,
                       "event": (num("PFS_CNSR") == 1).astype(int).values,       # in this table 1 marks an event
                       "os_months": num("OS").values, "os_event": (num("OS_CNSR") == 1).astype(int).values,
                       "mskcc": risk("MSKCC").values, "imdc": risk("IMDC").values,
                       "sample_site": c["Tumor_Sample_Primary_or_Metastasis"].str.capitalize().values,
                       "prior_therapies": num("Number_of_Prior_Therapies").values}, index=c["RNA_ID"].values)
    tables.append(("checkmate", cc.dropna(subset=["pfs_months"])))

    out = []
    for name, clin in tables:
        expr = pd.read_parquet(os.path.join(DER, f"{name}_expr.parquet"))
        ids = [i for i in clin.index if i in expr.columns]
        sc = score_table(expr[ids], members, background, extra_background=["PECAM1"]).join(clin.loc[ids])
        out.append(sc)
    allsc = pd.concat(out)
    for col in ("hif_raw", "hif_raw_no_mki67", "hif_raw_no_p5"):
        allsc[col.replace("_raw", "_z")] = (allsc[col] - ref["reference_mean"]) / ref["reference_sd"]
    allsc.index.name = "patient"
    allsc.to_csv(os.path.join(DER, "all_arms_scores.csv"))
    g = allsc.groupby(["trial", "arm"], sort=False)
    summary = g.agg(patients=("event", "size"), pfs_events=("event", "sum"), hif_z_mean=("hif_z", "mean"),
                    hif_z_sd=("hif_z", "std"), mki67_pct_median=("mki67_pct", "median"),
                    with_mskcc=("mskcc", "count"), with_imdc=("imdc", "count"))
    pd.set_option("display.width", 220)
    print(summary.round(3).to_string())
    summary.reset_index().to_csv(os.path.join(DER, "all_arms_summary.csv"), index=False)


if __name__ == "__main__":
    main()
