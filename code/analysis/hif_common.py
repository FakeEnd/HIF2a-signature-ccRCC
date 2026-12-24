"""Shared helpers for the HIF269 re-analysis from public data.

All paths are relative to the project root. Raw downloads live in data/raw/<source>/,
derived tables in data/derived/, and per-panel source data in source_data/.
"""
import csv
import os
from collections import defaultdict

import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW = os.path.join(ROOT, "data", "raw")
DER = os.path.join(ROOT, "data", "derived")
SRC = os.path.join(ROOT, "source_data")
os.makedirs(DER, exist_ok=True)

P5_GENES = ["MKI67", "AURKA", "BIRC5", "CCNB1", "MYBL2"]
ANGIO_GENES = ["VEGFA", "KDR", "ESM1", "PECAM1", "ANGPTL4", "CD34"]      # McDermott et al. 2018
TEFF_GENES = ["CD8A", "EOMES", "PRF1", "IFNG", "CD274"]                  # McDermott et al. 2018
EXCLUDED_IN_DRAFT = ["CASP16P", "EGFR-AS1", "LINC00460", "MYO19", "RN7SK", "SNORD99", "UHRF1"]
REF_MEAN_DRAFT, REF_SD_DRAFT = 0.00202905, 0.05301375


class Hgnc:
    """Map any symbol to its current approved HGNC symbol.

    A symbol is mapped when it is itself approved, or when it is a previous symbol
    or an alias of exactly one approved symbol. Ambiguous or unknown symbols are
    returned as None.
    """

    def __init__(self, path=None):
        path = path or os.path.join(RAW, "hgnc", "hgnc_complete_set.txt")
        self.approved = set()
        prev, alias = defaultdict(set), defaultdict(set)
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh, delimiter="\t"):
                if row.get("status", "Approved") != "Approved":
                    continue
                sym = row["symbol"]
                self.approved.add(sym)
                for p in filter(None, row.get("prev_symbol", "").strip('"').split("|")):
                    prev[p].add(sym)
                for a in filter(None, row.get("alias_symbol", "").strip('"').split("|")):
                    alias[a].add(sym)
        self.prev, self.alias = prev, alias

    def map(self, symbol):
        if symbol is None:
            return None
        s = str(symbol).strip()
        if s in self.approved:
            return s
        for table in (self.prev, self.alias):
            hit = table.get(s)
            if hit:
                return next(iter(hit)) if len(hit) == 1 else None
        return None

    def how(self, symbol):
        s = str(symbol).strip()
        if s in self.approved:
            return "approved"
        if s in self.prev:
            return "previous" if len(self.prev[s]) == 1 else "ambiguous previous"
        if s in self.alias:
            return "alias" if len(self.alias[s]) == 1 else "ambiguous alias"
        return "unknown"


def harmonize(expr, hgnc):
    """Rows = genes (index = symbols as given), columns = samples.

    Symbols are mapped to approved symbols; rows that map to the same symbol are
    collapsed to their median within each sample; unmapped rows are dropped.
    """
    mapped = pd.Index([hgnc.map(g) for g in expr.index], name="symbol")
    keep = mapped.notna()
    out = expr.loc[keep].copy()
    out.index = mapped[keep]
    if out.index.has_duplicates:
        out = out.groupby(level=0, sort=True).median()
    return out.sort_index()


def map_features_unique(names, hgnc, allowed):
    """Assign each allowed approved symbol to at most one measured feature.

    A feature whose own name is the approved symbol takes precedence over features that
    reach the symbol only through a previous symbol or an alias. A symbol carried by more
    than one feature of the same precedence is ambiguous and is dropped.
    Returns {approved symbol: index of the feature}.
    """
    exact, indirect = defaultdict(list), defaultdict(list)
    for i, n in enumerate(names):
        if n in hgnc.approved:
            exact[n].append(i)
        else:
            m = hgnc.map(n)
            if m:
                indirect[m].append(i)
    out = {}
    for sym in allowed:
        e, a = exact.get(sym, []), indirect.get(sym, [])
        if len(e) == 1:
            out[sym] = e[0]
        elif not e and len(a) == 1:
            out[sym] = a[0]
    return out


def rank_score(expr, members, background):
    """Centred single-sample rank score: [mean rank - (N + 1)/2] / (N - K)."""
    bg = expr.loc[background]
    ranks = bg.rank(axis=0, method="average")
    n, k = len(background), len(members)
    return (ranks.loc[members].mean(axis=0) - (n + 1) / 2) / (n - k)


def percentile_rank(expr, genes, background):
    """(rank - 1)/(N - 1) within each sample for each requested gene."""
    bg = expr.loc[background]
    ranks = bg.rank(axis=0, method="average")
    return (ranks.loc[genes] - 1) / (len(background) - 1)


def write_table(df, name, index=True):
    path = os.path.join(DER, name)
    df.to_csv(path, index=index)
    return path


def score_table(expr, members, background, extra_background=()):
    """All per-sample scores used in the study for one expression table (genes x samples)."""
    bg = expr.loc[background]
    ranks = bg.rank(axis=0, method="average")
    n = len(background)

    def centred(genes, r=ranks, size=n):
        genes = [g for g in genes if g in r.index]
        return (r.loc[genes].mean(axis=0) - (size + 1) / 2) / (size - len(genes))

    pct = (ranks - 1) / (n - 1)
    out = pd.DataFrame(index=expr.columns)
    out["hif_raw"] = centred(members)
    out["hif_raw_no_mki67"] = centred([g for g in members if g != "MKI67"])
    out["hif_raw_no_p5"] = centred([g for g in members if g not in P5_GENES])
    out["mki67_pct"] = pct.loc["MKI67"]
    out["p5"] = pct.loc[P5_GENES].mean(axis=0)
    out["epas1_pct"] = pct.loc["EPAS1"]
    out["teff"] = centred(TEFF_GENES)
    extra = [g for g in extra_background if g in expr.index and g not in bg.index]
    if extra:
        bg2 = expr.loc[list(background) + extra]
        out["angio"] = centred(ANGIO_GENES, bg2.rank(axis=0, method="average"), len(bg2))
    else:
        out["angio"] = centred(ANGIO_GENES)
    return out
