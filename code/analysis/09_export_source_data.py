#!/usr/bin/env python3
"""Write one tidy source-data file per figure panel into source_data/ from the derived tables.

Run after scripts 01-08 and 10-16:  python 09_export_source_data.py
"""
import json
import os
import shutil
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER, EXCLUDED_IN_DRAFT, SRC  # noqa: E402

AGREE = {"SS_2005", "SS_2023", "SS_2026"}      # donors whose GEO tissue label is "Tumor" for the specimen used


def save(df, name, index=False):
    df.to_csv(os.path.join(SRC, name), index=index)
    print(f"  {name:52s} {df.shape[0]:6d} rows")


def rd(name, **kw):
    return pd.read_csv(os.path.join(DER, name), **kw)


def main():
    os.makedirs(SRC, exist_ok=True)
    for old in os.listdir(SRC):
        os.remove(os.path.join(SRC, old))

    # ---- Fig. 1
    gm = rd("gene_set_mapping.csv")
    cov = gm[~gm["member"]].drop_duplicates("approved_symbol").set_index("approved_symbol")
    cov = cov[[c for c in cov.columns if c.startswith("covered_")]].astype(int)
    cov.columns = [c.replace("covered_", "") for c in cov.columns]
    save(cov[["JAVELIN", "IMmotion150", "Beuselinck", "CheckMate"]].sort_index().reset_index().rename(
        columns={"approved_symbol": "gene"}), "Fig1c_gene_coverage.csv")
    arms = rd("arms_cox.csv")
    a0 = arms[arms.model == "HIF269 alone"][["trial", "arm", "drug_class", "patients", "events"]].copy()
    a0["censored"] = a0["patients"] - a0["events"]
    save(a0.rename(columns={"events": "pfs_events"}), "Fig1d_treatment_arms.csv")
    save(gm.rename(columns={"member": "member_of_HIF269"}), "SupplementaryData1_gene_mapping.csv")
    shutil.copy(os.path.join(DER, "background_genes.txt"), os.path.join(SRC, "SupplementaryData1_background_genes.txt"))

    # ---- Fig. 2
    sc = rd("bulk_scores.csv", index_col=0)
    f2 = sc[["cohort", "hif_z", "hif_raw", "mki67_pct", "p5", "epas1_pct", "angio", "teff", "pfs_months", "event"]].copy()
    f2.columns = ["cohort", "hif269_reference_sd", "hif269_raw", "mki67_percentile", "p5", "epas1_percentile",
                  "angiogenesis_score", "t_effector_score", "pfs_months", "pfs_event"]
    save(f2.reset_index(), "Fig2abc_Fig6b_patient_scores.csv")
    save(rd("correlations.csv"), "Fig2d_spearman_correlations.csv")
    save(rd("composition_gene_correlations.csv"), "Fig2e_gene_correlations_with_MKI67.csv")
    save(rd("expression_unit_check.csv"), "Fig2f_expression_unit_check.csv")

    # ---- Fig. 3 (GSE159115) and single-cell robustness
    save(rd("sc159115_composition.csv"), "Fig3a_cell_composition.csv")
    lin = rd("sc159115_lineage_scores.csv")
    lin["geo_label_agrees"] = lin["donor"].isin(AGREE)
    save(lin[lin.lineage != "Unassigned"], "Fig3b_ef_lineage_scores.csv")
    w = lin.pivot(index="donor", columns="lineage", values="score")
    con = pd.concat([pd.DataFrame({"donor": w.index, "comparator": o, "tumour_minus_comparator": (w["Tumour"] - w[o]).values})
                     for o in ("Immune", "Endothelial", "Mural")]).dropna()
    con["geo_label_agrees"] = con["donor"].isin(AGREE)
    save(con, "Fig3c_paired_contrasts.csv")
    eq = rd("sc159115_equal_cells.csv")
    eq["geo_label_agrees"] = eq["donor"].isin(AGREE)
    save(eq, "Fig3d_equal_cells.csv")
    save(rd("sc_robustness_null.csv"), "Fig3g_ED_Fig1e_random_gene_sets.csv")
    save(rd("sc_robustness_contrasts.csv"), "Fig3h_ED_Fig1f_robustness_contrasts.csv")
    rob = rd("sc_robustness_summary.csv")
    save(rob, "Fig3gh_ED_Fig1ef_robustness_summary.csv")

    # ---- Fig. 4
    save(rd("cox_results.csv"), "Fig4ac_cox_models.csv")
    save(rd("cox_pooled.csv"), "Fig4_pooled_hazard_ratios.csv")
    save(rd("arms_km_curves.csv"), "Fig4b_Fig5d_ED_Fig2_km_curves.csv")
    save(rd("arms_km_summary.csv"), "Fig4b_Fig5d_ED_Fig2_km_summary.csv")
    save(rd("control_sets_summary.csv"), "Fig4d_control_gene_sets.csv")
    save(rd("control_sets_z.csv"), "Fig4d_control_gene_sets_all_statistics.csv")

    # ---- Fig. 5 (all treatment arms; signature composition)
    save(rd("all_arms_scores.csv"), "Fig5_all_arm_patient_scores.csv")
    save(arms, "Fig5ab_all_arms_cox.csv")
    save(rd("arms_cox_nivolumab_stratified.csv"), "Fig5_nivolumab_stratified_by_trial.csv")
    save(rd("arms_pooled.csv"), "Fig5a_pooled_hazard_ratios.csv")
    save(rd("arms_interactions.csv"), "Fig5c_treatment_interactions.csv")
    save(rd("composition_pooled.csv"), "Fig5e_subscore_pooled.csv")
    save(rd("composition_cox.csv"), "Fig5e_subscore_cox_by_arm.csv")
    save(rd("composition_subscores.csv"), "Fig5e_subscores_by_patient.csv")

    # ---- Fig. 6 (prediction models)
    save(rd("pred_cv_brier.csv"), "Fig6a_cv_brier.csv")
    save(rd("pred_cv_partitions.csv"), "Fig6a_cv_brier_all_partitions.csv")
    save(rd("pred_hull.csv"), "Fig6b_development_hull.csv")
    save(rd("pred_external.csv"), "Fig6c_performance_by_penalty.csv")
    save(rd("pred_differences.csv"), "Fig6de_external_differences.csv")
    save(rd("pred_calibration.csv"), "Fig6f_calibration.csv")
    save(rd("pred_patient_predictions.csv"), "Fig6_patient_predictions.csv")
    shutil.copy(os.path.join(DER, "pred_frozen_models.json"), os.path.join(SRC, "Fig6_frozen_models.json"))

    # ---- Extended Data Fig. 1 (GSE242299)
    save(rd("sc242299_patient_scores.csv"), "ED_Fig1ad_patient_scores.csv")
    save(rd("sc_common_background.csv"), "ED_Fig1b_common_background.csv")
    save(rd("sc242299_equal_cells.csv"), "ED_Fig1c_equal_cells.csv")
    save(rd("sc242299_library_check.csv"), "SupplementaryNote2_library_check.csv")
    save(rd("sc242299_verified_libraries.csv"), "SupplementaryNote2_verified_libraries.csv")
    save(rd("note3_identity_check.csv"), "SupplementaryNote3_identity_check.csv")

    # ---- key numbers in one file
    key = {"bulk_reference": json.load(open(os.path.join(DER, "bulk_reference.json"))),
           "sc159115": json.load(open(os.path.join(DER, "sc159115_summary.json"))),
           "sc242299": json.load(open(os.path.join(DER, "sc242299_summary.json"))),
           "sc242299_library_check": json.load(open(os.path.join(DER, "sc242299_library_check.json"))),
           "prediction": json.load(open(os.path.join(DER, "pred_summary.json"))),
           "composition": json.load(open(os.path.join(DER, "composition_summary.json"))),
           "excluded_genes": sorted(EXCLUDED_IN_DRAFT),
           "no_conflict_donors_median": float(con[(con.comparator == "Immune") & con.geo_label_agrees]["tumour_minus_comparator"].median())}
    json.dump(key, open(os.path.join(SRC, "key_results.json"), "w"), indent=1)
    print("  key_results.json")


if __name__ == "__main__":
    main()
