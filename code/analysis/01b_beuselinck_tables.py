#!/usr/bin/env python3
"""Gene-level expression and clinical tables for the Beuselinck cohort (E-MTAB-3267).

Inputs  : RMA output of 01_beuselinck_rma.R and the ArrayExpress sample table
Outputs : data/derived/beuselinck_rma_symbols.csv  rows = gene symbol of each annotated transcript
                                                    cluster (one row per cluster-symbol pair)
          data/derived/beuselinck_clinical.csv     PFS of the clear cell tumours treated with sunitinib
Run     : python 01b_beuselinck_tables.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER, RAW  # noqa: E402

x = pd.read_csv(os.path.join(DER, "beuselinck_rma_transcript_clusters.csv"), index_col=0)
x.index = x.index.astype(str)
ann = pd.read_csv(os.path.join(DER, "beuselinck_transcript_cluster_annotation.csv"), dtype=str)
ann = ann.dropna(subset=["SYMBOL"]).drop_duplicates(["PROBEID", "SYMBOL"])
g = x.loc[ann["PROBEID"].values]
g.index = pd.Index(ann["SYMBOL"].values, name="symbol")
g.to_csv(os.path.join(DER, "beuselinck_rma_symbols.csv"))
print(f"transcript clusters {x.shape[0]}; cluster-symbol pairs {g.shape[0]}; distinct symbols {g.index.nunique()}")

s = pd.read_csv(os.path.join(RAW, "beuselinck", "E-MTAB-3267.sdrf.txt"), sep="\t")
s["array"] = s["Array Data File"].str.replace(r"\.CEL$", "", regex=True)
t = s[(s["Characteristics[histology type]"] == "Clear Cell")].copy()
t["event"] = pd.to_numeric(t["Characteristics[progression]"], errors="coerce")
t["pfs_months"] = pd.to_numeric(t["Characteristics[progression free survival]"], errors="coerce")
t = t.dropna(subset=["event", "pfs_months"])
t["donor"] = t["Characteristics[individual]"]
out = t.set_index("array")[["pfs_months", "event", "donor"]]
out["event"] = out["event"].astype(int)
assert out.index.isin(x.columns).all() and out["donor"].is_unique
out.to_csv(os.path.join(DER, "beuselinck_clinical.csv"))
print(f"clear cell tumours with PFS {len(out)}; events {int(out.event.sum())}; "
      f"PFS months median {out.pfs_months.median():.1f}, min {out.pfs_months.min():.1f}")
