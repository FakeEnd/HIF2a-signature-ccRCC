#!/usr/bin/env python3
"""Calibration of the frozen two-input models at 12 months.

Patients of each cohort are split into thirds of predicted PFS at 12 months; the mean prediction
of each third is compared with its Kaplan-Meier estimate (with 95% confidence interval).

Input  : data/derived/pred_patient_predictions.csv (penalty 0.001)
Output : data/derived/pred_calibration.csv
Run    : python 15_calibration.py
"""
import os
import sys

import pandas as pd
from lifelines import KaplanMeierFitter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER  # noqa: E402

p = pd.read_csv(os.path.join(DER, "pred_patient_predictions.csv"), index_col=0)
rows = []
for cohort, d in p.groupby("cohort", sort=False):
    for model in ("Two-input linear Cox", "Two-input neural Cox", "MKI67 linear Cox"):
        col = f"pfs12_{model}"
        third = pd.qcut(d[col].rank(method="first"), 3, labels=["Lowest", "Middle", "Highest"])
        for t, g in d.groupby(third, observed=True):
            km = KaplanMeierFitter().fit(g.pfs_months, g.event)
            ci = km.confidence_interval_survival_function_
            at = ci[ci.index <= 12.0].iloc[-1] if (ci.index <= 12.0).any() else ci.iloc[0]
            rows.append(dict(cohort=cohort, model=model, predicted_third=t, patients=len(g), events=int(g.event.sum()),
                             mean_predicted_pfs_12m=float(g[col].mean()), km_pfs_12m=float(km.predict(12.0)),
                             km_ci_low=float(at.iloc[0]), km_ci_high=float(at.iloc[1])))
out = pd.DataFrame(rows)
out.to_csv(os.path.join(DER, "pred_calibration.csv"), index=False)
pd.set_option("display.width", 200)
print(out[out.model != "MKI67 linear Cox"].round(3).to_string(index=False))
