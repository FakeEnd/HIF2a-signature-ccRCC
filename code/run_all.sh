#!/bin/bash
# Reproduce every analysis and figure of the HIF269 study from the public inputs.
#   bash code/run_all.sh            (run from the project folder)
# Needs: Python 3.9+ with the packages in requirements.txt; R with Bioconductor packages oligo,
#        pd.hugene.1.0.st.v1 and hugene10sttranscriptcluster.db. Set PY to the Python interpreter
#        to use.
set -euo pipefail
PY="${PY:-python3}"
cd "$(dirname "$0")/.."
A=code/analysis; D=data/derived; R=data/raw
mkdir -p "$D"

bash code/download_data.sh all                                   # about 6.5 GB of public files

# unpack archives
mkdir -p "$D/beuselinck_cel" "$D/gse159115_raw" "$D/gse242299"
for z in "$R"/beuselinck/E-MTAB-3267.raw.*.zip; do unzip -n -q "$z" -d "$D/beuselinck_cel"; done
tar -xf "$R/gse159115/GSE159115_RAW.tar" -C "$D/gse159115_raw"
[ -f "$D/gse242299/all_cells.h5ad" ] || gunzip -c "$R/gse242299/GSE242299_all_cells_50236_33538.h5ad.gz" > "$D/gse242299/all_cells.h5ad"
"$PY" - <<'PYEOF'
import h5py, pandas as pd
f = h5py.File("data/derived/gse242299/all_cells.h5ad", "r"); obs = f["obs"]; cats = obs["__categories"]
def col(k):
    d = obs[k][:]
    if k in cats:
        return pd.Categorical.from_codes(d, [x.decode() for x in cats[k][:]])
    return pd.Series([x.decode() if isinstance(x, bytes) else x for x in d])
df = pd.DataFrame({k: col(k) for k in ("library", "sample", "patient", "tissue", "cell_type", "broad_cell_type", "cell_group", "library_name", "sex")})
df["total_counts"] = pd.to_numeric(col("total_counts")); df["n_counts"] = pd.to_numeric(col("n_counts"))
df.index = [x.decode() for x in obs["_index"][:]]
df.to_csv("data/derived/gse242299/obs.csv")
PYEOF

# large workbooks to text
"$PY" $A/xlsx_sheet_to_tsv.py "$R/javelin101/41591_2020_1044_MOESM3_ESM.xlsx" S11_Clinical_data "$D/javelin_clinical.tsv" 1
"$PY" $A/xlsx_sheet_to_tsv.py "$R/javelin101/41591_2020_1044_MOESM3_ESM.xlsx" S13_Gene_expression_TPM "$D/javelin_tpm.tsv" 1
"$PY" $A/xlsx_sheet_to_tsv.py "$R/checkmate/41591_2020_839_MOESM2_ESM.xlsx" S4A_RNA_Expression "$D/checkmate_expression.tsv" 1
"$PY" $A/xlsx_sheet_to_tsv.py "$R/checkmate/41591_2020_839_MOESM2_ESM.xlsx" S1_Clinical_and_Immune_Data "$D/checkmate_clinical.tsv" 1

Rscript $A/01_beuselinck_rma.R "$D/beuselinck_cel" "$D"
"$PY" $A/01b_beuselinck_tables.py
"$PY" $A/02_gene_set_and_coverage.py
"$PY" $A/03_bulk_scores.py
"$PY" $A/04_single_cell_gse159115.py
"$PY" $A/05_cox_models.py
"$PY" $A/06_single_cell_gse242299.py
"$PY" $A/06b_gse242299_library_check.py
"$PY" $A/07_prediction_models.py
"$PY" $A/08_control_gene_sets.py
"$PY" $A/10_expression_unit_check.py
"$PY" $A/11_all_arms_scores.py                                   # seven further treatment arms
"$PY" $A/12_treatment_arms_models.py
"$PY" $A/13_single_cell_robustness.py
"$PY" $A/14_signature_composition.py
"$PY" $A/15_calibration.py
"$PY" $A/16_note3_identity_check.py
"$PY" $A/09_export_source_data.py                                # last: collects every derived table

"$PY" code/make_figures.py --journal cancers                       # Figures 1-7, S1 and S2 into figures_cancers/
