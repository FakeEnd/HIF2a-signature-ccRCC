# A HIF-2α inhibition-derived gene signature in clear cell renal cell carcinoma: code and source data

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25587537.svg)](https://doi.org/10.5281/zenodo.25587537)

Code and source data for the study

> Jin J.\*, Fu H.\*, Liang Q. Proliferation and cellular composition shape the interpretation of a
> HIF-2α inhibition-derived gene signature in clear cell renal cell carcinoma. Manuscript submitted
> for publication, 2026. (\* equal contribution)

HIF269 is a 269-gene signature built from the genes that respond to pharmacological inhibition of
HIF-2α (Courtney et al., Clin. Cancer Res. 2020). This repository reproduces every analysis and
figure of the study from public data and holds the values plotted in every figure. No patient-level
data from belzutifan trials are used or included.

## Contents

| Path | Purpose |
|---|---|
| `code/download_data.sh` | Downloads each public input into `data/raw/` and lists its source |
| `code/run_all.sh` | Downloads the inputs, runs every analysis in order and draws the figures |
| `code/analysis/01` to `08`, `10` to `16` | Analyses; each writes tables to `data/derived/` |
| `code/analysis/09_export_source_data.py` | Run last; collects the tables behind every figure into `source_data/` |
| `code/analysis/hif_common.py` | Gene-symbol mapping, the HIF269 score and shared helpers |
| `code/make_figures.py` | Draws Figures 1 to 7, S1 and S2 from `source_data/` |
| `source_data/` | One file per figure panel or table, plus the gene mapping and the ranking background |

`data/` and the figure folders are created when the code runs and are not part of the repository.

## Reproduce the analysis

From the top folder of the repository:

```bash
PY=/path/to/python bash code/run_all.sh
```

`run_all.sh` downloads the public inputs (about 6.5 GB, no account needed), unpacks them, runs the
analysis scripts in order, exports the source data and draws the figures. The single-cell
replication cohort accounts for 5 GB of the download. About 15 GB of free disk space is needed.

Requirements:

- Python 3.9 or later with the packages in `requirements.txt`. The published results were obtained
  with Python 3.9.6, pandas 2.3.3, NumPy 2.0.2, SciPy 1.13.1 and lifelines 0.30.0.
- R (4.6.2 was used) with the Bioconductor packages `oligo` (1.78.0), `pd.hugene.1.0.st.v1` (3.14.1)
  and `hugene10sttranscriptcluster.db` (8.8.0), for the Beuselinck microarrays.
- `curl`, `unzip` and `tar`.

Random seeds are fixed in the scripts. On 10 December 2026 every step after the download was re-run
from the raw files in an empty folder and reproduced all 45 source-data files byte for byte.

Some scripts print lines that start with `draft:`. These are values from an earlier internal draft,
kept as a check during re-analysis; the values in `source_data/` are the ones reported in the article.

## Redraw the figures only

The figures can be drawn from `source_data/` without downloading anything:

```bash
python code/make_figures.py --journal cancers
```

This writes `Figure_1` to `Figure_7`, `Figure_S1` and `Figure_S2` as PDF, PNG and 600 d.p.i. TIFF
into `figures_cancers/` (needs matplotlib, numpy, pandas and pillow; the submitted figures were drawn
with Python 3.12 and matplotlib 3.11.2). Without `--journal cancers` the same figures are written
with lower-case panel labels into `figures/`.

## Source data

File names start with the panels they feed, in the working labels used by the scripts. For example,
`Fig4ac_cox_models.csv` holds the values for Figure 4A and 4C. The working labels map to the article
as follows:

| Prefix in `source_data/` | In the article |
|---|---|
| `Fig1` to `Fig7` | Figures 1 to 7 (panels a, b, c are A, B, C) |
| `ED_Fig1`, `ED_Fig2` | Figures S1 and S2 |
| `SupplementaryNote2` | Note S2 (integrity checks of the single-cell data) |
| `SupplementaryNote3` | Note S1 (equivalence of the signature with and without its proliferation members) |
| `SupplementaryData1` | Data S1 (gene mapping and ranking background) |

Files that are useful on their own:

| File | Content |
|---|---|
| `Fig2abc_Fig6b_patient_scores.csv` | One row per patient in the three sunitinib cohorts (514 patients): HIF269, MKI67 percentile, the five-gene proliferation index (P5) and other scores, with PFS |
| `Fig5_all_arm_patient_scores.csv` | One row per patient in the nine arms of JAVELIN Renal 101, IMmotion150 and CheckMate 009, 010 and 025 (1,300 patients): scores, PFS and clinical covariates |
| `Fig5e_subscores_by_patient.csv` | Sub-scores of the signature for all 1,353 patients in the ten treatment arms |
| `Fig3b_ef_lineage_scores.csv`, `ED_Fig1ad_patient_scores.csv` | Pseudobulk scores by donor and cell compartment in GSE159115 and GSE242299 |
| `Fig6_frozen_models.json`, `Fig6_patient_predictions.csv` | Parameters of the frozen prediction models and their predictions for each patient |
| `SupplementaryData1_gene_mapping.csv`, `SupplementaryData1_background_genes.txt` | Mapping of the source gene list to the 269 members, and the 19,167-gene ranking background |
| `key_results.json` | Headline numbers of the study in one file |

## Public inputs

All inputs are public and are downloaded by `code/download_data.sh`.

| Input | Source |
|---|---|
| Pharmacological gene list | Supplementary Table S4 of Courtney et al., Clin. Cancer Res. 2020 (https://doi.org/10.1158/1078-0432.22474506.v1) |
| JAVELIN Renal 101 | Supplementary expression and clinical tables of Motzer et al., Nat. Med. 2020 (https://doi.org/10.1038/s41591-020-1044-8) |
| CheckMate 009, 010 and 025 | Supplementary expression and clinical tables of Braun et al., Nat. Med. 2020 (https://doi.org/10.1038/s41591-020-0839-y) |
| IMmotion150 | cBioPortal datahub, study `rcc_iatlas_immotion150_2018` |
| Beuselinck cohort | ArrayExpress, accession E-MTAB-3267 |
| Single-cell discovery cohort | GEO, accession GSE159115 |
| Single-cell replication cohort | GEO, accession GSE242299 |
| Gene symbols | HGNC complete set (https://www.genenames.org) |

## Licence

The code is released under the MIT License (see `LICENSE`). The derived tables in `source_data/` are
released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0). Columns
reproduced from the public inputs (patient identifiers, treatment arm, survival times and events, and
clinical covariates) remain subject to the terms of their sources, listed above.

## Citation

Please cite the article and this repository. The releases are archived at Zenodo:
https://doi.org/10.5281/zenodo.25587537 (all versions; this DOI resolves to the latest release).
Version 1.0.0 is https://doi.org/10.5281/zenodo.25587538. `CITATION.cff` gives the reference for the
repository; the reference for the article will be added here on publication.
