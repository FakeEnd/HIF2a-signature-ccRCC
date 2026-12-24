#!/usr/bin/env Rscript
# RMA normalization of the Beuselinck sunitinib cohort (ArrayExpress E-MTAB-3267,
# Affymetrix Human Gene 1.0 ST arrays) and annotation of transcript clusters with gene symbols.
#
# Usage: Rscript 01_beuselinck_rma.R <dir with CEL files> <output dir>
# Needs: Bioconductor packages oligo, pd.hugene.1.0.st.v1, hugene10sttranscriptcluster.db
suppressPackageStartupMessages({
  library(oligo)
  library(hugene10sttranscriptcluster.db)
})
args <- commandArgs(trailingOnly = TRUE)
cel_dir <- args[1]; out_dir <- args[2]
cel <- list.celfiles(cel_dir, full.names = TRUE)
cat("CEL files:", length(cel), "\n")
raw <- read.celfiles(cel)
eset <- rma(raw, target = "core")                     # background correction, quantile normalization, median polish
x <- exprs(eset)
colnames(x) <- sub("\\.CEL$", "", basename(colnames(x)), ignore.case = TRUE)
cat("transcript clusters:", nrow(x), " arrays:", ncol(x), "\n")
write.csv(round(x, 5), file.path(out_dir, "beuselinck_rma_transcript_clusters.csv"))
ann <- AnnotationDbi::select(hugene10sttranscriptcluster.db, keys = rownames(x),
                             columns = c("SYMBOL", "ENTREZID"), keytype = "PROBEID")
write.csv(ann, file.path(out_dir, "beuselinck_transcript_cluster_annotation.csv"), row.names = FALSE)
cat("annotation rows:", nrow(ann), " with symbol:", sum(!is.na(ann$SYMBOL)), "\n")
writeLines(capture.output(sessionInfo()), file.path(out_dir, "beuselinck_rma_sessionInfo.txt"))
