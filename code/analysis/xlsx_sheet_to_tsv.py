#!/usr/bin/env python3
"""Stream one worksheet of a large .xlsx file to a tab-separated text file.

Usage: python xlsx_sheet_to_tsv.py <workbook.xlsx> <sheet name> <out.tsv> [rows to skip]
"""
import csv
import sys
import warnings

import openpyxl

warnings.filterwarnings("ignore")
book, sheet, out = sys.argv[1:4]
skip = int(sys.argv[4]) if len(sys.argv) > 4 else 0
ws = openpyxl.load_workbook(book, read_only=True, data_only=True)[sheet]
n = 0
with open(out, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t", lineterminator="\n")
    for i, row in enumerate(ws.iter_rows(values_only=True)):
        if i < skip:
            continue
        w.writerow(["" if c is None else c for c in row])
        n += 1
print(f"{sheet}: wrote {n} rows to {out}")
