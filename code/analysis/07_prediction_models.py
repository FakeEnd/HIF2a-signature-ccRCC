#!/usr/bin/env python3
"""Penalized linear and neural Cox models on two inputs (HIF269, MKI67): tuning in JAVELIN
Renal 101, frozen transfer to IMmotion150 and Beuselinck, and external evaluation.

Models  : linear Cox on MKI67 alone; linear Cox on HIF269 + MKI67; neural Cox on the same two
          inputs (linear term + tanh hidden layers of 4 and 2 units; 26 parameters)
Loss    : mean negative Breslow partial log-likelihood + penalty x sum of squared weights
Tuning  : five folds stratified by event, standardization inside folds, penalties 0.001/0.01/0.1,
          out-of-fold IPCW Brier error at 12 months; repeated over 100 random partitions because
          the choice of penalty for the neural model depends on the partition
Frozen  : every model is refitted on all development data at each penalty and transferred
          unchanged (parameters, standardization constants and Breslow baseline hazard)
Outputs : data/derived/pred_cv_partitions.csv, pred_cv_brier.csv, pred_external.csv,
          pred_differences.csv, pred_patient_predictions.csv, pred_hull.csv, pred_summary.json
Run     : python 07_prediction_models.py
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import ConvexHull, Delaunay

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER  # noqa: E402

HORIZON, PENALTIES, N_FOLDS, N_BOOT, SEED = 12.0, (0.001, 0.01, 0.1), 5, 2000, 20261209
INIT_SEEDS = (11, 23, 37)                  # three fixed starts for every cross-validation fit
FINAL_SEEDS = tuple(range(101, 121))       # twenty starts for the models that are frozen
N_CV_REPEATS = 100                          # random five-fold partitions
EXTRA_PENALTIES = (1.0,)                    # post hoc: a much stronger penalty


# ------------------------------------------------------------------ Cox partial likelihood
class CoxData:
    def __init__(self, time, event):
        order = np.argsort(time, kind="mergesort")
        self.order = order
        t, d = time[order], event[order].astype(float)
        self.d = d
        self.first = np.searchsorted(t, t, side="left")          # first index sharing each time
        self.last = np.searchsorted(t, t, side="right") - 1       # last index sharing each time
        self.n = len(t)

    def loglik_grad(self, f):
        """Breslow partial log-likelihood and its gradient with respect to f (original order)."""
        fo = f[self.order]
        m = fo.max()
        e = np.exp(fo - m)
        risk = np.cumsum(e[::-1])[::-1][self.first]               # sum over those still at risk
        ll = np.sum(self.d * (fo - m - np.log(risk)))
        a = np.cumsum(self.d / risk)[self.last]
        g = np.empty(self.n)
        g[self.order] = self.d - e * a
        return ll, g


# ------------------------------------------------------------------ models
class Linear:
    name = "linear"

    def __init__(self, p):
        self.p = p
        self.size = p

    def init(self, rng):
        return np.zeros(self.p)

    def forward(self, theta, x):
        return x @ theta, None

    def backward(self, theta, x, cache, g):
        return x.T @ g

    def penalty(self, theta):
        return np.sum(theta ** 2), 2 * theta


class Neural:
    """f(x) = w.x + v.tanh(W2 tanh(W1 x + b1) + b2); weights are penalized, biases are not."""
    name = "neural"

    def __init__(self, p, h1=4, h2=2):
        self.p, self.h1, self.h2 = p, h1, h2
        self.slices, i = {}, 0
        for key, n in (("w", p), ("W1", h1 * p), ("b1", h1), ("W2", h2 * h1), ("b2", h2), ("v", h2)):
            self.slices[key] = slice(i, i + n)
            i += n
        self.size = i

    def unpack(self, theta):
        s = self.slices
        return (theta[s["w"]], theta[s["W1"]].reshape(self.h1, self.p), theta[s["b1"]],
                theta[s["W2"]].reshape(self.h2, self.h1), theta[s["b2"]], theta[s["v"]])

    def init(self, rng):
        theta = rng.normal(0, 0.5, self.size)
        theta[self.slices["w"]] = 0
        theta[self.slices["b1"]] = 0
        theta[self.slices["b2"]] = 0
        return theta

    def forward(self, theta, x):
        w, W1, b1, W2, b2, v = self.unpack(theta)
        a1 = np.tanh(x @ W1.T + b1)
        a2 = np.tanh(a1 @ W2.T + b2)
        return x @ w + a2 @ v, (a1, a2)

    def backward(self, theta, x, cache, g):
        w, W1, b1, W2, b2, v = self.unpack(theta)
        a1, a2 = cache
        dz2 = np.outer(g, v) * (1 - a2 ** 2)
        dz1 = (dz2 @ W2) * (1 - a1 ** 2)
        return np.concatenate([x.T @ g, (dz1.T @ x).ravel(), dz1.sum(0), (dz2.T @ a1).ravel(), dz2.sum(0), a2.T @ g])

    def penalty(self, theta):
        mask = np.ones(self.size)
        mask[self.slices["b1"]] = 0
        mask[self.slices["b2"]] = 0
        return np.sum(mask * theta ** 2), 2 * mask * theta


def train(model, x, time, event, penalty, seeds=(0,)):
    cox = CoxData(time, event)
    n = len(time)

    def objective(theta):
        f, cache = model.forward(theta, x)
        ll, g = cox.loglik_grad(f)
        pen, dpen = model.penalty(theta)
        return -ll / n + penalty * pen, -model.backward(theta, x, cache, g) / n + penalty * dpen

    best = None
    for s in seeds:
        res = minimize(objective, model.init(np.random.default_rng(s)), jac=True, method="L-BFGS-B",
                       options=dict(maxiter=5000, ftol=1e-12, gtol=1e-8))
        if best is None or res.fun < best.fun:
            best = res
    return best.x, float(best.fun)


class Frozen:
    """Standardization constants, parameters and Breslow baseline hazard, fixed after training."""

    def __init__(self, model, cols, x_raw, time, event, penalty, seeds):
        self.model, self.cols, self.penalty = model, cols, penalty
        self.mu, self.sd = x_raw.mean(0), x_raw.std(0, ddof=1)
        x = (x_raw - self.mu) / self.sd
        self.theta, self.objective = train(model, x, time, event, penalty, seeds)
        f = model.forward(self.theta, x)[0]
        self.offset = f.mean()
        e = np.exp(f - self.offset)
        tt = np.unique(time[event == 1])
        h = np.array([np.sum((time == t) & (event == 1)) / e[time >= t].sum() for t in tt])
        self.h0_at_horizon = float(h[tt <= HORIZON].sum())

    def risk(self, x_raw):
        return self.model.forward(self.theta, (x_raw - self.mu) / self.sd)[0] - self.offset

    def surv(self, x_raw):
        return np.exp(-self.h0_at_horizon * np.exp(self.risk(x_raw)))


# ------------------------------------------------------------------ evaluation
def km(time, event):
    """Kaplan-Meier estimate; returns the distinct times and the survival just after each time."""
    tt = np.unique(time)
    at_risk = np.array([(time >= t).sum() for t in tt])
    d = np.array([((time == t) & (event == 1)).sum() for t in tt])
    return tt, np.cumprod(1 - d / at_risk)


def step(tt, s, t, left=False):
    idx = np.searchsorted(tt, t, side="left" if left else "right") - 1
    out = np.where(idx >= 0, s[np.clip(idx, 0, len(s) - 1)], 1.0)
    return out


def ipcw_brier(time, event, surv_pred, horizon=HORIZON):
    tt, g = km(time, 1 - event)                                   # censoring distribution
    g_t = max(float(step(tt, g, np.array([horizon]))[0]), 1e-8)
    g_ti = np.maximum(step(tt, g, time, left=True), 1e-8)         # G(T-)
    died = (time <= horizon) & (event == 1)
    alive = time > horizon
    return float(np.mean(died * (0 - surv_pred) ** 2 / g_ti + alive * (1 - surv_pred) ** 2 / g_t))


def km_at(time, event, horizon=HORIZON):
    tt, s = km(time, event)
    return float(step(tt, s, np.array([horizon]))[0])


def harrell_c(time, event, risk):
    conc = ties = total = 0.0
    for i in np.where(event == 1)[0]:
        later = time > time[i]
        total += later.sum()
        conc += (risk[i] > risk[later]).sum()
        ties += (risk[i] == risk[later]).sum()
    return float((conc + 0.5 * ties) / total)


def stratified_folds(event, k, rng):
    folds = np.empty(len(event), int)
    for v in (0, 1):
        idx = rng.permutation(np.where(event == v)[0])
        folds[idx] = np.arange(len(idx)) % k
    return folds


def main():
    sc = pd.read_csv(os.path.join(DER, "bulk_scores.csv"), index_col=0)
    dev = sc[sc.cohort == "JAVELIN"]
    time, event = dev.pfs_months.values, dev.event.values
    specs = {"MKI67 linear Cox": (Linear, ["mki67_pct"]),
             "Two-input linear Cox": (Linear, ["hif_raw", "mki67_pct"]),
             "Two-input neural Cox": (Neural, ["hif_raw", "mki67_pct"])}

    # ---- repeated five-fold cross-validation in the development cohort
    rng = np.random.default_rng(SEED)
    rec = []
    for rep in range(N_CV_REPEATS):
        folds = stratified_folds(event, N_FOLDS, rng)
        for name, (cls, cols) in specs.items():
            seeds = INIT_SEEDS if cls is Neural else (0,)
            for pen in PENALTIES:
                oof = np.empty(len(dev))
                for k in range(N_FOLDS):
                    tr, te = folds != k, folds == k
                    fz = Frozen(cls(len(cols)), cols, dev[cols].values[tr], time[tr], event[tr], pen, seeds)
                    oof[te] = fz.surv(dev[cols].values[te])
                rec.append(dict(partition=rep, model=name, penalty=pen, cv_brier_12m=ipcw_brier(time, event, oof)))
    rec = pd.DataFrame(rec)
    rec.to_csv(os.path.join(DER, "pred_cv_partitions.csv"), index=False)
    pick = rec.loc[rec.groupby(["partition", "model"])["cv_brier_12m"].idxmin()]
    freq = pick.groupby(["model", "penalty"]).size().unstack(fill_value=0)
    cv = rec.groupby(["model", "penalty"], sort=False)["cv_brier_12m"].agg(["mean", "std"]).reset_index()
    cv["times_selected"] = [int(freq.loc[m, p]) if p in freq.columns else 0 for m, p in zip(cv.model, cv.penalty)]
    cv["partitions"] = N_CV_REPEATS
    cv.to_csv(os.path.join(DER, "pred_cv_brier.csv"), index=False)
    # in how many partitions does the weakly penalized neural model beat the linear model in CV?
    w = rec[rec.penalty == PENALTIES[0]].pivot(index="partition", columns="model", values="cv_brier_12m")
    neural_better = int((w["Two-input neural Cox"] < w["Two-input linear Cox"]).sum())
    print(cv.round(4).to_string(index=False))
    print(f"partitions in which the neural model at penalty {PENALTIES[0]} has the lower CV Brier error: "
          f"{neural_better} of {N_CV_REPEATS}")

    # ---- models refitted on all development data at every penalty, then frozen
    frozen = {(name, pen): Frozen(cls(len(cols)), cols, dev[cols].values, time, event, pen,
                                  FINAL_SEEDS if cls is Neural else (0,))
              for name, (cls, cols) in specs.items() for pen in PENALTIES + EXTRA_PENALTIES}

    json.dump([dict(model=n, penalty=pen, inputs=fz.cols, input_mean=fz.mu.tolist(), input_sd=fz.sd.tolist(),
                    parameters=fz.theta.tolist(), linear_predictor_offset=float(fz.offset),
                    baseline_cumulative_hazard_12m=fz.h0_at_horizon, training_objective=fz.objective)
               for (n, pen), fz in frozen.items()], open(os.path.join(DER, "pred_frozen_models.json"), "w"), indent=1)
    hull_pts = dev[["mki67_pct", "hif_raw"]].values
    hull = ConvexHull(hull_pts)
    tri = Delaunay(hull_pts[hull.vertices])
    pd.DataFrame(hull_pts[hull.vertices], columns=["mki67_pct", "hif_raw"]).to_csv(os.path.join(DER, "pred_hull.csv"), index=False)

    ext_rows, diff_rows, pred_rows = [], [], []
    weak = PENALTIES[0]
    comparisons = [("Add HIF269 to the MKI67-only linear Cox model", "MKI67 linear Cox", "Two-input linear Cox"),
                   ("Replace the two-input linear Cox model with the neural Cox model", "Two-input linear Cox", "Two-input neural Cox")]
    for cohort in ("JAVELIN", "IMmotion150", "Beuselinck"):
        d = sc[sc.cohort == cohort]
        t, e = d.pfs_months.values, d.event.values
        outside = tri.find_simplex(d[["mki67_pct", "hif_raw"]].values) < 0
        kmv = km_at(t, e)
        ref = ipcw_brier(t, e, np.full(len(d), kmv))
        for (n, pen), fz in frozen.items():
            sv, rk = fz.surv(d[fz.cols].values), fz.risk(d[fz.cols].values)
            b = ipcw_brier(t, e, sv)
            ext_rows.append(dict(cohort=cohort, role="development (apparent)" if cohort == "JAVELIN" else "external",
                                 model=n, penalty=pen, patients=len(d), events=int(e.sum()), brier_12m=b,
                                 km_reference_brier=ref, scaled_brier=1 - b / ref, harrell_c=harrell_c(t, e, rk),
                                 mean_predicted_pfs_12m=float(sv.mean()), km_pfs_12m=kmv,
                                 outside_development_hull=int(outside.sum())))
        preds = {n: frozen[(n, weak)].surv(d[frozen[(n, weak)].cols].values) for n in specs}
        risks = {n: frozen[(n, weak)].risk(d[frozen[(n, weak)].cols].values) for n in specs}
        out = pd.DataFrame({"cohort": cohort, "pfs_months": t, "event": e, "mki67_pct": d.mki67_pct.values,
                            "hif_raw": d.hif_raw.values, "outside_development_hull": outside}, index=d.index)
        for n in specs:
            out[f"pfs12_{n}"] = preds[n]
            out[f"risk_{n}"] = risks[n]
        pred_rows.append(out)
        if cohort == "JAVELIN":
            continue
        brng = np.random.default_rng(SEED + len(d))
        boot = {c[0]: ([], []) for c in comparisons}
        for _ in range(N_BOOT):
            idx = brng.integers(0, len(d), len(d))
            tb, eb = t[idx], e[idx]
            if eb.sum() < 2:
                continue
            for lab, a_, b_ in comparisons:
                boot[lab][0].append(ipcw_brier(tb, eb, preds[a_][idx]) - ipcw_brier(tb, eb, preds[b_][idx]))
                boot[lab][1].append(harrell_c(tb, eb, risks[b_][idx]) - harrell_c(tb, eb, risks[a_][idx]))
        for lab, a_, b_ in comparisons:
            db = ipcw_brier(t, e, preds[a_]) - ipcw_brier(t, e, preds[b_])
            dc = harrell_c(t, e, risks[b_]) - harrell_c(t, e, risks[a_])
            lo_b, hi_b = np.percentile(boot[lab][0], [2.5, 97.5])
            lo_c, hi_c = np.percentile(boot[lab][1], [2.5, 97.5])
            diff_rows.append(dict(cohort=cohort, comparison=lab, reference=a_, challenger=b_, penalty=weak,
                                  brier_reference_minus_challenger=db, brier_ci_low=lo_b, brier_ci_high=hi_b,
                                  c_challenger_minus_reference=dc, c_ci_low=lo_c, c_ci_high=hi_c))
    ext = pd.DataFrame(ext_rows)
    ext.to_csv(os.path.join(DER, "pred_external.csv"), index=False)
    pd.DataFrame(diff_rows).to_csv(os.path.join(DER, "pred_differences.csv"), index=False)
    pd.concat(pred_rows).to_csv(os.path.join(DER, "pred_patient_predictions.csv"))
    json.dump({"cv_partitions": N_CV_REPEATS, "neural_better_than_linear_at_weakest_penalty": neural_better,
               "weakest_penalty": weak}, open(os.path.join(DER, "pred_summary.json"), "w"), indent=1)
    pd.set_option("display.width", 250)
    print(ext[ext.penalty.isin(PENALTIES)].drop(columns=["role", "patients", "events"]).round(3).to_string(index=False))
    print(pd.DataFrame(diff_rows).drop(columns=["reference", "challenger"]).round(3).to_string(index=False))
    print("draft: CV Brier neural 0.205, linear 0.209 (both at 0.001). External Brier neural/linear: IMmotion150 0.364/0.236, "
          "Beuselinck 0.331/0.237; C linear 0.599/0.625, neural 0.420/0.471; mean predicted PFS12 neural/linear/KM: "
          "0.061/0.318/0.380 and 0.337/0.545/0.520; hull 86/89 and 12/53; add-HIF269 Brier gain 0.055 and 0.001")


if __name__ == "__main__":
    main()
