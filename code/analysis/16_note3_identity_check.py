#!/usr/bin/env python3
"""Numerical check of the identities in Supplementary Note 3.

HIF269 is a linear combination of the score without its proliferation members and the
proliferation covariate. For each sunitinib cohort this script checks (i) the identity itself,
(ii) that the two parameterizations of the Cox model have the same maximized log-likelihood and
(iii) that their signature coefficients differ by the factor a (or a').

Output : data/derived/note3_identity_check.csv
Run    : python 16_note3_identity_check.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER  # noqa: E402


def main():
    n = json.load(open(os.path.join(DER, "bulk_reference.json")))["n_background"]
    den = 269 * (n - 269)
    a, b = 268 * (n - 268) / den, (n - 1) / den
    a2, b2 = 264 * (n - 264) / den, 5 * (n - 1) / den
    sc = pd.read_csv(os.path.join(DER, "bulk_scores.csv"), index_col=0)
    rows = []
    for cohort, d in sc.groupby("cohort", sort=False):
        fit = lambda cols: CoxPHFitter().fit(d[["pfs_months", "event"] + cols], "pfs_months", "event")
        full_m, red_m = fit(["hif_raw", "mki67_pct"]), fit(["hif_raw_no_mki67", "mki67_pct"])
        full_p, red_p = fit(["hif_raw", "p5"]), fit(["hif_raw_no_p5", "p5"])
        rows.append(dict(
            cohort=cohort,
            identity_error_mki67=float(np.abs(d.hif_raw - (a * d.hif_raw_no_mki67 + b * d.mki67_pct - b / 2)).max()),
            identity_error_p5=float(np.abs(d.hif_raw - (a2 * d.hif_raw_no_p5 + b2 * d.p5 - b2 / 2)).max()),
            loglik_diff_mki67=abs(full_m.log_likelihood_ - red_m.log_likelihood_),
            loglik_diff_p5=abs(full_p.log_likelihood_ - red_p.log_likelihood_),
            coef_ratio_mki67=red_m.params_["hif_raw_no_mki67"] / full_m.params_["hif_raw"], a=a,
            coef_ratio_p5=red_p.params_["hif_raw_no_p5"] / full_p.params_["hif_raw"], a2=a2))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(DER, "note3_identity_check.csv"), index=False)
    pd.set_option("display.width", 220)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
