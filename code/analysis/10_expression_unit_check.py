#!/usr/bin/env python3
"""Are the public expression values normalized for transcript length?

Within each sample, the percentile rank of nine of the longest human transcripts is compared with
that of ribosomal protein genes (short, abundant) and of MKI67. If very long genes rank near the
top of every sample, the values behave like counts that were not divided by transcript length.

Output : data/derived/expression_unit_check.csv
Run    : python 10_expression_unit_check.py
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER  # noqa: E402

LONG = ["TTN", "NEB", "SYNE1", "MACF1", "DST", "OBSCN", "HMCN1", "MUC16", "DNAH5"]
bg = [g for g in open(os.path.join(DER, "background_genes.txt")).read().split("\n") if g]
sc = pd.read_csv(os.path.join(DER, "bulk_scores.csv"), index_col=0)
rows = []
for cohort in ("JAVELIN", "IMmotion150", "Beuselinck"):
    e = pd.read_parquet(os.path.join(DER, f"{cohort.lower()}_expr.parquet")).loc[bg, sc.index[sc.cohort == cohort]]
    pct = ((e.rank() - 1) / (len(bg) - 1)).median(axis=1)
    rp = [g for g in bg if g.startswith(("RPL", "RPS")) and not g.startswith(("RPS6K", "RPL3L"))]
    rows.append(dict(cohort=cohort, value_min=float(e.min().min()), value_median=float(e.stack().median()),
                     value_max=float(e.max().max()),
                     long_genes_median_percentile=float(pct[[g for g in LONG if g in pct.index]].median()),
                     ribosomal_protein_genes_median_percentile=float(pct[rp].median()), n_ribosomal_genes=len(rp),
                     mki67_median_percentile=float(pct["MKI67"]),
                     mki67_percentile_iqr_low=float(sc.loc[sc.cohort == cohort, "mki67_pct"].quantile(0.25)),
                     mki67_percentile_iqr_high=float(sc.loc[sc.cohort == cohort, "mki67_pct"].quantile(0.75))))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(DER, "expression_unit_check.csv"), index=False)
pd.set_option("display.width", 220)
print(out.round(3).to_string(index=False))
