#!/bin/bash
# Download the public inputs of the HIF269 study into data/raw/ (one folder per source).
# Usage:  bash download_data.sh [core|large|all]
#   core  : everything except the 5 GB single-cell matrix of GSE242299   (about 1.2 GB)
#   large : only GSE242299_all_cells_50236_33538.h5ad.gz                  (about 5.0 GB)
# Downloads resume if interrupted. No account or login is needed for any file.
set -u
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RAW="$ROOT/data/raw"
UA="hif269-reanalysis/1.0"
WHAT="${1:-all}"

get() {  # get <subdir> <filename> <url>
  mkdir -p "$RAW/$1"
  local out="$RAW/$1/$2"
  echo "[$(date +%H:%M:%S)] $1/$2"
  curl -L --fail --retry 5 --retry-delay 5 -C - -sS -A "$UA" -o "$out" "$3" \
    || echo "FAILED: $1/$2"
  ls -l "$out" 2>/dev/null | awk '{printf "    %.1f MB\n", $5/1048576}'
}

if [ "$WHAT" = core ] || [ "$WHAT" = all ]; then
  # PT2399 gene list: Supplementary Tables S2-S9 of Courtney et al., Clin. Cancer Res. 2020
  get courtney2020 Courtney2020_Tables_S2-S9.xlsx "https://ndownloader.figshare.com/files/39926001"
  # HGNC symbol table (approved, previous and alias symbols)
  get hgnc hgnc_complete_set.txt "https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt"
  # JAVELIN Renal 101: supplementary data of Motzer et al., Nat. Med. 2020
  get javelin101 41591_2020_1044_MOESM3_ESM.xlsx "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-020-1044-8/MediaObjects/41591_2020_1044_MOESM3_ESM.xlsx"
  # CheckMate 009/010/025: supplementary data of Braun et al., Nat. Med. 2020
  get checkmate 41591_2020_839_MOESM2_ESM.xlsx "https://static-content.springer.com/esm/art%3A10.1038%2Fs41591-020-0839-y/MediaObjects/41591_2020_839_MOESM2_ESM.xlsx"
  # IMmotion150: iAtlas-harmonized release in the cBioPortal datahub
  CB="https://media.githubusercontent.com/media/cBioPortal/datahub/master/public/rcc_iatlas_immotion150_2018"
  for f in data_clinical_patient.txt data_clinical_sample.txt data_mrna_seq_tpm.txt; do
    get immotion150 "$f" "$CB/$f"
  done
  # Beuselinck cohort: ArrayExpress E-MTAB-3267 (raw CEL files and sample table)
  AE="https://ftp.ebi.ac.uk/pub/databases/microarray/data/experiment/MTAB/E-MTAB-3267"
  for f in E-MTAB-3267.sdrf.txt E-MTAB-3267.idf.txt E-MTAB-3267.raw.1.zip E-MTAB-3267.raw.2.zip E-MTAB-3267.raw.3.zip; do
    get beuselinck "$f" "$AE/$f"
  done
  # Single-cell discovery cohort: GEO GSE159115
  G1="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE159nnn/GSE159115/suppl"
  get gse159115 GSE159115_ccRCC_anno.csv.gz "$G1/GSE159115_ccRCC_anno.csv.gz"
  get gse159115 GSE159115_RAW.tar "$G1/GSE159115_RAW.tar"
  # Single-cell replication cohort: GEO GSE242299 (per-library matrices)
  G2="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE242nnn/GSE242299/suppl"
  get gse242299 GSE242299_RAW.tar "$G2/GSE242299_RAW.tar"
fi

if [ "$WHAT" = large ] || [ "$WHAT" = all ]; then
  G2="https://ftp.ncbi.nlm.nih.gov/geo/series/GSE242nnn/GSE242299/suppl"
  get gse242299 GSE242299_all_cells_50236_33538.h5ad.gz "$G2/GSE242299_all_cells_50236_33538.h5ad.gz"
fi
echo "[$(date +%H:%M:%S)] done ($WHAT)"
