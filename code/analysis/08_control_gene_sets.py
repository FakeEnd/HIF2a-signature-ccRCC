#!/usr/bin/env python3
"""Matched control gene sets: can gene sets with similar abundance, or similar abundance and
similar correlation with MKI67, reproduce the PFS signal of the pharmacological gene list?

Target  : HIF269 without MKI67 (268 genes)
Pool    : background genes that are not among the 276 candidate genes
Designs : (A) matched on decile of mean abundance in JAVELIN (sunitinib arm)
          (B) matched on decile of mean abundance and decile of Spearman correlation with MKI67;
              when a cell of the 10 x 10 grid holds too few pool genes, the nearest correlation
              deciles within the same abundance decile are used
Each design gives 1,000 control sets drawn without replacement; the same sets are scored in the
other cohorts. Expression, never PFS, is used to build the sets.
Statistic: signed one-degree-of-freedom Cox score statistic (Breslow ties) for adding a score to
          a base model with the angiogenesis and T-effector programmes.
Outputs : data/derived/control_sets_z.csv, control_sets_summary.csv
Run     : python 08_control_gene_sets.py
"""
import os
import sys

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER  # noqa: E402

N_SETS, SEED = 1000, 20261209


def read_list(name):
    return [g for g in open(os.path.join(DER, name)).read().split("\n") if g]


def score_z(time, event, base, x):
    """Score statistics for adding each column of x to a Cox model that already contains `base`."""
    cph = CoxPHFitter().fit(pd.DataFrame(base).assign(t=time, e=event), "t", "e")
    eta = base @ cph.params_.values
    w = np.exp(eta - eta.max())
    q = base.shape[1]
    u = np.zeros(x.shape[1])
    v_xx = np.zeros(x.shape[1])
    v_xz = np.zeros((x.shape[1], q))
    v_zz = np.zeros((q, q))
    for t in np.unique(time[event == 1]):
        risk = time >= t
        d = int(((time == t) & (event == 1)).sum())
        wr = w[risk] / w[risk].sum()
        xr, zr = x[risk], base[risk]
        mx, mz = wr @ xr, wr @ zr
        u += x[(time == t) & (event == 1)].sum(0) - d * mx
        v_xx += d * (wr @ (xr ** 2) - mx ** 2)
        v_xz += d * ((xr * wr[:, None]).T @ zr - np.outer(mx, mz))
        v_zz += d * ((zr * wr[:, None]).T @ zr - np.outer(mz, mz))
    var = v_xx - np.einsum("ij,jk,ik->i", v_xz, np.linalg.inv(v_zz), v_xz)
    return u / np.sqrt(var)


def coherence(expr_ranks_resid, sets):
    """Mean pairwise correlation among members, from unit-norm residual rank vectors."""
    out = []
    for idx in sets:
        r = expr_ranks_resid[idx]
        k = len(idx)
        out.append((np.sum(r.sum(0) ** 2) - k) / (k * (k - 1)))
    return np.array(out)


def main():
    members, background = read_list("hif_members.txt"), read_list("background_genes.txt")
    candidates = set(pd.read_csv(os.path.join(DER, "gene_set_mapping.csv"))["approved_symbol"].dropna())
    sc = pd.read_csv(os.path.join(DER, "bulk_scores.csv"), index_col=0)
    target = [g for g in members if g != "MKI67"]
    bg = pd.Index(background)
    pool = np.array([g not in candidates for g in bg])
    t_idx = bg.get_indexer(target)

    # matching variables from JAVELIN (sunitinib arm)
    ids = sc.index[sc.cohort == "JAVELIN"]
    ej = pd.read_parquet(os.path.join(DER, "javelin_expr.parquet")).loc[background, ids]
    abundance = ej.mean(axis=1).values
    rk = ej.rank(axis=1).values
    rk = rk - rk.mean(1, keepdims=True)
    mk = rk[bg.get_loc("MKI67")]
    den = np.sqrt((rk ** 2).sum(1) * (mk ** 2).sum())
    rho = np.divide(rk @ mk, den, out=np.zeros(len(bg)), where=den > 0)      # constant genes: rho = 0
    dec_a = np.minimum((rankdata(abundance) - 1) * 10 // len(bg), 9).astype(int)
    dec_r = np.minimum((rankdata(rho) - 1) * 10 // len(bg), 9).astype(int)

    rng = np.random.default_rng(SEED)
    sets = {"abundance": [], "abundance_and_proliferation": []}
    pool_a = {a: np.where(pool & (dec_a == a))[0] for a in range(10)}
    pool_ar = {(a, r): np.where(pool & (dec_a == a) & (dec_r == r))[0] for a in range(10) for r in range(10)}
    need_a = np.bincount(dec_a[t_idx], minlength=10)
    need_ar = {}
    for i in t_idx:
        need_ar[(dec_a[i], dec_r[i])] = need_ar.get((dec_a[i], dec_r[i]), 0) + 1
    borrowed = 0
    for _ in range(N_SETS):
        sets["abundance"].append(np.concatenate([rng.choice(pool_a[a], need_a[a], replace=False) for a in range(10) if need_a[a]]))
        chosen, used = [], set()
        for (a, r), k in sorted(need_ar.items()):
            order = sorted(range(10), key=lambda rr: (abs(rr - r), -rr))      # nearest correlation deciles first
            take = []
            for rr in order:
                avail = np.array([g for g in pool_ar[(a, rr)] if g not in used], dtype=int)
                n_take = min(k - len(take), len(avail))
                if n_take:
                    pick = rng.choice(avail, n_take, replace=False)
                    take.extend(pick)
                    used.update(pick.tolist())
                    borrowed += n_take if rr != r else 0
                if len(take) == k:
                    break
            chosen.extend(take)
        sets["abundance_and_proliferation"].append(np.array(chosen))
    print(f"target genes {len(target)}; pool {int(pool.sum())}; mean correlation with MKI67: target {rho[t_idx].mean():.3f}, "
          f"abundance-matched {np.mean([rho[s].mean() for s in sets['abundance']]):.3f}, doubly matched "
          f"{np.mean([rho[s].mean() for s in sets['abundance_and_proliferation']]):.3f}; genes borrowed from a "
          f"neighbouring correlation decile per set {borrowed / N_SETS:.1f}")

    rho_target = float(rho[t_idx].mean())
    rho_a = float(np.mean([rho[s_].mean() for s_ in sets["abundance"]]))
    rho_b = float(np.mean([rho[s_].mean() for s_ in sets["abundance_and_proliferation"]]))
    z_rows, summary = [], []
    n, k = len(bg), len(target)
    for cohort in ("JAVELIN", "IMmotion150", "Beuselinck"):
        d = sc[sc.cohort == cohort]
        expr = pd.read_parquet(os.path.join(DER, f"{cohort.lower()}_expr.parquet")).loc[background, d.index]
        ranks = expr.rank(axis=0, method="average").values                       # within-sample ranks
        centre = lambda idx: (ranks[idx].mean(0) - (n + 1) / 2) / (n - len(idx))
        all_sets = [t_idx] + sets["abundance"] + sets["abundance_and_proliferation"]
        x = np.column_stack([centre(s) for s in all_sets])
        x = (x - x.mean(0)) / x.std(0, ddof=1)
        z = score_z(d.pfs_months.values, d.event.values, d[["angio", "teff"]].values, x)
        # coherence: partial rank correlation among members given MKI67 (ranks across patients)
        gr = expr.rank(axis=1).values
        gr = gr - gr.mean(1, keepdims=True)
        m = gr[bg.get_loc("MKI67")]
        res = gr - np.outer(np.nan_to_num(gr @ m) / (m @ m), m)
        norm = np.sqrt((res ** 2).sum(1, keepdims=True))
        res = np.divide(res, norm, out=np.zeros_like(res), where=norm > 0)
        coh = coherence(res, all_sets)
        for j, (design, zz, cc) in enumerate(zip(["target"] + ["abundance"] * N_SETS + ["abundance_and_proliferation"] * N_SETS, z, coh)):
            z_rows.append(dict(cohort=cohort, design=design, set=j, z=zz, coherence=cc))
        za, zb = z[1:1 + N_SETS], z[1 + N_SETS:]
        summary.append(dict(cohort=cohort, target_z=z[0], n_sets=N_SETS,
                            abundance_ge_target=int((za >= z[0]).sum()),
                            abundance_and_proliferation_ge_target=int((zb >= z[0]).sum()),
                            abundance_and_proliferation_below_target=int((zb < z[0]).sum()),
                            target_coherence=coh[0],
                            max_coherence_doubly_matched=coh[1 + N_SETS:].max(),
                            doubly_matched_with_higher_coherence=int((coh[1 + N_SETS:] >= coh[0]).sum()),
                            mean_rho_mki67_target=rho_target, mean_rho_mki67_abundance_matched=rho_a,
                            mean_rho_mki67_doubly_matched=rho_b))
    pd.DataFrame(z_rows).to_csv(os.path.join(DER, "control_sets_z.csv"), index=False)
    summary = pd.DataFrame(summary)
    summary.to_csv(os.path.join(DER, "control_sets_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(summary.round(3).to_string(index=False))
    print("draft: target Z 4.46 / 1.70 / 2.47; abundance-matched >= target 0 / 46 / 17; doubly matched 654 / 325 / 974; "
          "coherence 0.131 / 0.108 / 0.097, above every doubly matched control")


if __name__ == "__main__":
    main()
