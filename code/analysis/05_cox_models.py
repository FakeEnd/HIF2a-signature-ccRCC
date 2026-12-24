#!/usr/bin/env python3
"""Cox models for PFS under sunitinib, collinearity, pooling and model checks.

Input   : data/derived/bulk_scores.csv
Outputs : data/derived/cox_results.csv        HRs, CIs, likelihood-ratio tests, VIFs, PH checks
          data/derived/cox_pooled.csv         fixed-effect inverse-variance pooled HRs
          data/derived/correlations.csv       Spearman correlations of HIF269 with comparators
Run     : python 05_cox_models.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import proportional_hazard_test
from scipy.stats import chi2, norm, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER  # noqa: E402

warnings.filterwarnings("ignore")
MODELS = {"HIF269 alone": [], "adjusted for MKI67": ["mki67_pct"], "adjusted for P5": ["p5"]}


def fit(df, covs):
    cph = CoxPHFitter()  # Efron's method for ties
    cph.fit(df[["pfs_months", "event"] + covs], duration_col="pfs_months", event_col="event")
    return cph


def main():
    sc = pd.read_csv(os.path.join(DER, "bulk_scores.csv"), index_col=0)
    rows, corr = [], []
    for cohort, d in sc.groupby("cohort", sort=False):
        r = lambda a, b: spearmanr(d[a], d[b]).correlation
        corr.append(dict(cohort=cohort, n=len(d), MKI67=r("hif_raw", "mki67_pct"),
                         MKI67_signature_without_MKI67=r("hif_raw_no_mki67", "mki67_pct"), P5=r("hif_raw", "p5"),
                         T_effector=r("hif_raw", "teff"), Angiogenesis=r("hif_raw", "angio"),
                         EPAS1=r("hif_raw", "epas1_pct"), sd_of_HIF269_in_reference_units=d["hif_z"].std(ddof=1)))
        for label, adj in MODELS.items():
            full = fit(d, ["hif_z"] + adj)
            b, se = full.params_["hif_z"], full.standard_errors_["hif_z"]
            if adj:
                red = fit(d, adj)
                lr = 2 * (full.log_likelihood_ - red.log_likelihood_)
                vif = 1 / (1 - np.corrcoef(d["hif_z"], d[adj[0]])[0, 1] ** 2)
            else:
                lr = full.log_likelihood_ratio_test().test_statistic
                vif = np.nan
            ph = proportional_hazard_test(full, d[["pfs_months", "event", "hif_z"] + adj], time_transform="rank")
            # functional form: does a quadratic term in the score improve the fit?
            d2 = d.assign(hif_z2=d["hif_z"] ** 2)
            quad = fit(d2, ["hif_z", "hif_z2"] + adj)
            lr_quad = 2 * (quad.log_likelihood_ - full.log_likelihood_)
            # same model on the cohort's own s.d. scale
            own = b * d["hif_z"].std(ddof=1)
            rows.append(dict(cohort=cohort, model=label, patients=len(d), events=int(d["event"].sum()),
                             log_hr=b, se=se, hr=np.exp(b), ci_low=np.exp(b - 1.959964 * se),
                             ci_high=np.exp(b + 1.959964 * se), lr_chi2=lr, lr_p=chi2.sf(lr, 1), vif=vif,
                             ph_test_p_hif=float(ph.summary.loc["hif_z", "p"]),
                             quadratic_term_lr_p=chi2.sf(lr_quad, 1), hr_per_own_cohort_sd=np.exp(own)))
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(DER, "cox_results.csv"), index=False)
    pd.DataFrame(corr).to_csv(os.path.join(DER, "correlations.csv"), index=False)

    pooled = []
    for label, g in res.groupby("model", sort=False):
        w = 1 / g["se"] ** 2
        b = (w * g["log_hr"]).sum() / w.sum()
        se = 1 / np.sqrt(w.sum())
        q = (w * (g["log_hr"] - b) ** 2).sum()
        pooled.append(dict(model=label, cohorts=len(g), hr=np.exp(b), ci_low=np.exp(b - 1.959964 * se),
                           ci_high=np.exp(b + 1.959964 * se), p=2 * norm.sf(abs(b / se)), cochran_q=q,
                           q_df=len(g) - 1, q_p=chi2.sf(q, len(g) - 1) if len(g) > 1 else np.nan))
    pd.DataFrame(pooled).to_csv(os.path.join(DER, "cox_pooled.csv"), index=False)

    pd.set_option("display.width", 250)
    show = res.copy()
    show["HR (95% CI)"] = show.apply(lambda r: f"{r.hr:.2f} ({r.ci_low:.2f}-{r.ci_high:.2f})", axis=1)
    print(show[["cohort", "model", "patients", "events", "HR (95% CI)", "lr_p", "vif", "ph_test_p_hif",
                "quadratic_term_lr_p", "hr_per_own_cohort_sd"]].round(4).to_string(index=False))
    print(pd.DataFrame(pooled).round(3).to_string(index=False))
    print(pd.DataFrame(corr).round(3).to_string(index=False))
    print("draft HRs: JAVELIN 1.53 (1.32-1.77), 1.48 (1.11-1.96) P .0068, 1.03 (0.72-1.48) P .868, VIF 7.32 | "
          "IMmotion150 1.33 (0.96-1.83), 1.28 (0.84-1.97) P .262, 0.59 (0.25-1.39) P .231, VIF 5.57 | "
          "Beuselinck 1.59 (1.11-2.28), 1.55 (0.61-3.90) P .357, 1.03 (0.31-3.45) P .960, VIF 10.04")


if __name__ == "__main__":
    main()
