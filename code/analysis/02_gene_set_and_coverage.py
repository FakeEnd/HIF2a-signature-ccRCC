#!/usr/bin/env python3
"""Rebuild the HIF269 gene set and the ranking background from the public files.

Inputs  : data/raw/courtney2020, data/raw/hgnc, harmonized expression tables in data/derived
Outputs : data/derived/gene_set_mapping.csv      (277 source entries -> approved symbols, coverage)
          data/derived/hif_members.txt           (signature members)
          data/derived/background_genes.txt      (ranking background)
          data/derived/<cohort>_expr.parquet     (harmonized gene x sample tables)
Run     : python 02_gene_set_and_coverage.py
"""
import os
import sys
import warnings

import openpyxl
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER, EXCLUDED_IN_DRAFT, RAW, Hgnc, harmonize  # noqa: E402

warnings.filterwarnings("ignore")
hg = Hgnc()


def load_s4():
    wb = openpyxl.load_workbook(os.path.join(RAW, "courtney2020", "Courtney2020_Tables_S2-S9.xlsx"),
                                read_only=True, data_only=True)
    rows = [r for r in wb["Supp Table S4"].iter_rows(values_only=True) if r[0] is not None][2:]
    df = pd.DataFrame(rows, columns=["source_name", "logFC", "FDR"])
    df["source_name"] = df["source_name"].astype(str).str.strip()
    df["approved_symbol"] = [hg.map(n) for n in df["source_name"]]
    df["mapping"] = [hg.how(n) for n in df["source_name"]]
    return df


def load_expression():
    out = {}
    j = pd.read_csv(os.path.join(DER, "javelin_tpm.tsv"), sep="\t", index_col=0)
    out["JAVELIN"] = j
    i = pd.read_csv(os.path.join(RAW, "immotion150", "data_mrna_seq_tpm.txt"), sep="\t", index_col=0)
    i = i.drop(columns=[c for c in i.columns if c.lower().startswith("entrez")], errors="ignore")
    out["IMmotion150"] = i
    c = pd.read_csv(os.path.join(DER, "checkmate_expression.tsv"), sep="\t", index_col=0)
    out["CheckMate"] = c
    b_path = os.path.join(DER, "beuselinck_rma_symbols.csv")
    if os.path.exists(b_path):
        out["Beuselinck"] = pd.read_csv(b_path, index_col=0)
    return out


def main():
    s4 = load_s4()
    genes = sorted(set(s4["approved_symbol"].dropna()))
    print(f"S4 entries {len(s4)} -> unique approved symbols {len(genes)}")
    raw = load_expression()
    harmonized = {}
    for name, df in raw.items():
        df = df[~df.index.isna()]
        df.index = df.index.astype(str)
        h = harmonize(df.apply(pd.to_numeric, errors="coerce"), hg)
        harmonized[name] = h
        cov = [g for g in genes if g in h.index]
        missing = sorted(set(genes) - set(cov))
        print(f"{name:12s} rows {df.shape[0]:6d} -> approved genes {h.shape[0]:6d}; samples {h.shape[1]:4d}; "
              f"covers {len(cov)}/{len(genes)}; missing {missing}")
        h.to_parquet(os.path.join(DER, f"{name.lower()}_expr.parquet"))
        s4[f"covered_{name}"] = s4["approved_symbol"].isin(h.index)
    cols = [c for c in s4.columns if c.startswith("covered_")]
    s4["member"] = s4[cols].all(axis=1)
    members = sorted(set(s4.loc[s4["member"], "approved_symbol"]))
    excluded = sorted(set(genes) - set(members))
    background = sorted(set.intersection(*[set(h.index) for h in harmonized.values()]))
    print(f"resources used: {list(harmonized)}")
    print(f"members {len(members)}; excluded {excluded}")
    print(f"same exclusions as the draft: {excluded == sorted(EXCLUDED_IN_DRAFT)}")
    print(f"background genes {len(background)} (draft: 19,080)")
    s4.to_csv(os.path.join(DER, "gene_set_mapping.csv"), index=False)
    open(os.path.join(DER, "hif_members.txt"), "w").write("\n".join(members) + "\n")
    open(os.path.join(DER, "background_genes.txt"), "w").write("\n".join(background) + "\n")


if __name__ == "__main__":
    main()
