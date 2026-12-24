#!/usr/bin/env python3
"""HIF269 and PFS in every treatment arm on disk: is the association specific to a treatment?

Per arm      : Cox models with HIF269 alone, with MKI67, with P5 and, where recorded, with MKI67
               and the clinical risk group (MSKCC or IMDC)
Per trial    : treatment-by-score interaction between randomized arms (baseline hazard stratified
               by arm; score, MKI67 and MKI67-by-arm in both models; 1-d.f. likelihood-ratio test)
Across arms  : fixed-effect inverse-variance pooling and Cochran's Q, overall and by drug class
Descriptive  : Kaplan-Meier curves by tertile of the score within arm

Outputs : data/derived/arms_cox.csv, arms_interactions.csv, arms_pooled.csv, arms_km_curves.csv,
          arms_km_summary.csv
Run     : python 12_treatment_arms_models.py
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from scipy.stats import chi2, norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER  # noqa: E402

warnings.filterwarnings("ignore")
CLASS = {"Sunitinib": "VEGFR TKI", "Avelumab + axitinib": "PD-(L)1 combination", "Atezolizumab": "PD-(L)1 alone",
         "Atezolizumab + bevacizumab": "PD-(L)1 combination", "Nivolumab": "PD-(L)1 alone", "Everolimus": "mTOR inhibitor"}
ORDER = [("JAVELIN Renal 101", "Sunitinib"), ("IMmotion150", "Sunitinib"), ("Beuselinck", "Sunitinib"),
         ("JAVELIN Renal 101", "Avelumab + axitinib"), ("IMmotion150", "Atezolizumab + bevacizumab"),
         ("IMmotion150", "Atezolizumab"), ("CheckMate 025", "Nivolumab"), ("CheckMate 010", "Nivolumab"),
         ("CheckMate 009", "Nivolumab"), ("CheckMate 025", "Everolimus")]


def cox(df, covs, strata=None):
    cols = ["pfs_months", "event"] + covs + ([strata] if strata else [])
    return CoxPHFitter().fit(df[cols], "pfs_months", "event", strata=[strata] if strata else None)


def dummies(df, col):
    d = pd.get_dummies(df[col], prefix=col, dtype=float)
    ref = [c for c in d.columns if c.endswith("Favorable")]
    d = d.drop(columns=ref[:1] if ref else d.columns[:1])
    d.columns = [c.replace(" ", "_") for c in d.columns]
    return d


def fit_row(d, label, adj, extra=None, strata=None):
    dd = d.copy()
    covs = list(adj)
    if extra is not None:
        dm = dummies(dd, extra)
        dd = dd.join(dm)
        covs += list(dm.columns)
    full, red = cox(dd, ["hif_z"] + covs, strata), (cox(dd, covs, strata) if covs else None)
    b, se = full.params_["hif_z"], full.standard_errors_["hif_z"]
    lr = 2 * (full.log_likelihood_ - red.log_likelihood_) if red is not None else full.log_likelihood_ratio_test().test_statistic
    return dict(model=label, patients=len(dd), events=int(dd["event"].sum()), log_hr=b, se=se, hr=np.exp(b),
                ci_low=np.exp(b - 1.959964 * se), ci_high=np.exp(b + 1.959964 * se), lr_p=chi2.sf(lr, 1))


def pool(g):
    w = 1 / g["se"] ** 2
    b = (w * g["log_hr"]).sum() / w.sum()
    se = 1 / np.sqrt(w.sum())
    q = (w * (g["log_hr"] - b) ** 2).sum()
    k = len(g)
    return dict(arms=k, patients=int(g["patients"].sum()), events=int(g["events"].sum()), hr=np.exp(b),
                ci_low=np.exp(b - 1.959964 * se), ci_high=np.exp(b + 1.959964 * se), p=2 * norm.sf(abs(b / se)),
                cochran_q=q, q_df=k - 1, q_p=chi2.sf(q, k - 1) if k > 1 else np.nan,
                i2=max(0.0, (q - (k - 1)) / q) if k > 1 and q > 0 else 0.0)


def main():
    a = pd.read_csv(os.path.join(DER, "all_arms_scores.csv"), index_col=0)
    b = pd.read_csv(os.path.join(DER, "bulk_scores.csv"), index_col=0)
    b = b[b.cohort == "Beuselinck"].assign(trial="Beuselinck", arm="Sunitinib")
    a = pd.concat([a, b[[c for c in a.columns if c in b.columns]]])
    a["drug_class"] = a["arm"].map(CLASS)

    rows = []
    for trial, arm in ORDER:
        d = a[(a.trial == trial) & (a.arm == arm)]
        base = dict(trial=trial, arm=arm, drug_class=CLASS[arm])
        rows.append({**base, **fit_row(d, "HIF269 alone", [])})
        rows.append({**base, **fit_row(d, "adjusted for MKI67", ["mki67_pct"]),
                     "vif": 1 / (1 - np.corrcoef(d.hif_z, d.mki67_pct)[0, 1] ** 2)})
        rows.append({**base, **fit_row(d, "adjusted for P5", ["p5"]),
                     "vif": 1 / (1 - np.corrcoef(d.hif_z, d.p5)[0, 1] ** 2)})
        for risk in ("mskcc", "imdc"):
            if risk in d.columns and d[risk].notna().sum() >= 0.8 * len(d) and d[risk].nunique() == 3:
                dr = d.dropna(subset=[risk])
                rows.append({**base, **fit_row(dr, f"adjusted for MKI67 and {risk.upper()}", ["mki67_pct"], extra=risk)})
                rows.append({**base, **fit_row(dr, f"adjusted for P5 and {risk.upper()}", ["p5"], extra=risk)})
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(DER, "arms_cox.csv"), index=False)

    # nivolumab pooled over the three CheckMate trials, baseline hazard stratified by trial
    niv = a[a.arm == "Nivolumab"].copy()
    extra_rows = [{"trial": "CheckMate 009/010/025", "arm": "Nivolumab", "drug_class": CLASS["Nivolumab"],
                   **fit_row(niv, lab, adj, strata="trial")}
                  for lab, adj in (("HIF269 alone", []), ("adjusted for MKI67", ["mki67_pct"]), ("adjusted for P5", ["p5"]))]
    pd.DataFrame(extra_rows).to_csv(os.path.join(DER, "arms_cox_nivolumab_stratified.csv"), index=False)

    pooled = []
    for model in ("HIF269 alone", "adjusted for MKI67", "adjusted for P5"):
        g = res[res.model == model]
        pooled.append(dict(model=model, group="All arms", **pool(g)))
        for cls, gg in g.groupby("drug_class", sort=False):
            pooled.append(dict(model=model, group=cls, **pool(gg)))
    pooled = pd.DataFrame(pooled)
    pooled.to_csv(os.path.join(DER, "arms_pooled.csv"), index=False)

    inter = []
    for trial, exp, ctl in (("JAVELIN Renal 101", "Avelumab + axitinib", "Sunitinib"),
                            ("IMmotion150", "Atezolizumab + bevacizumab", "Sunitinib"),
                            ("IMmotion150", "Atezolizumab", "Sunitinib"), ("CheckMate 025", "Nivolumab", "Everolimus")):
        d = a[(a.trial == trial) & a.arm.isin([exp, ctl])].copy()
        d["x"] = (d.arm == exp).astype(float)
        d["hif_x"], d["mki_x"], d["p5_x"] = d.hif_z * d.x, d.mki67_pct * d.x, d.p5 * d.x
        for lab, adj in (("HIF269 alone", []), ("adjusted for MKI67", ["mki67_pct", "mki_x"]), ("adjusted for P5", ["p5", "p5_x"])):
            full, red = cox(d, ["hif_z", "hif_x"] + adj, "x"), cox(d, ["hif_z"] + adj, "x")
            bb, se = full.params_["hif_x"], full.standard_errors_["hif_x"]
            lr = 2 * (full.log_likelihood_ - red.log_likelihood_)
            inter.append(dict(trial=trial, experimental=exp, control=ctl, model=lab, patients=len(d), events=int(d.event.sum()),
                              hr_ratio=np.exp(bb), ci_low=np.exp(bb - 1.959964 * se), ci_high=np.exp(bb + 1.959964 * se),
                              interaction_lr_p=chi2.sf(lr, 1), hr_control=np.exp(full.params_["hif_z"]),
                              hr_experimental=np.exp(full.params_["hif_z"] + bb)))
    inter = pd.DataFrame(inter)
    inter.to_csv(os.path.join(DER, "arms_interactions.csv"), index=False)

    curves, ksum = [], []
    for trial, arm in ORDER:
        d = a[(a.trial == trial) & (a.arm == arm)].copy()
        if len(d) < 80:
            continue
        d["tertile"] = pd.qcut(d.hif_z, 3, labels=["Low", "Middle", "High"])
        for t, g in d.groupby("tertile", observed=True):
            km = KaplanMeierFitter().fit(g.pfs_months, g.event)
            sf = km.survival_function_.reset_index()
            sf.columns = ["months", "pfs"]
            curves.append(sf.assign(trial=trial, arm=arm, tertile=t))
            ksum.append(dict(trial=trial, arm=arm, tertile=t, patients=len(g), events=int(g.event.sum()),
                             median_pfs_months=km.median_survival_time_,
                             pfs_12m=float(km.predict(12.0)), hif_z_min=g.hif_z.min(), hif_z_max=g.hif_z.max()))
    pd.concat(curves).to_csv(os.path.join(DER, "arms_km_curves.csv"), index=False)
    pd.DataFrame(ksum).to_csv(os.path.join(DER, "arms_km_summary.csv"), index=False)

    pd.set_option("display.width", 250)
    show = res.assign(HR=res.apply(lambda r: f"{r.hr:.2f} ({r.ci_low:.2f}-{r.ci_high:.2f})", axis=1))
    print(show[["trial", "arm", "model", "patients", "events", "HR", "lr_p", "vif"]].round(3).to_string(index=False))
    print(pd.DataFrame(extra_rows)[["trial", "model", "patients", "events", "hr", "ci_low", "ci_high", "lr_p"]].round(3).to_string(index=False))
    print(pooled.round(3).to_string(index=False))
    print(inter.round(3).to_string(index=False))
    print(pd.DataFrame(ksum).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
