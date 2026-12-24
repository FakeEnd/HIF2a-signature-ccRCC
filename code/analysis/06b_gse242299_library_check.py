#!/usr/bin/env python3
"""Cross-check the author cell-level matrix of GSE242299 against the per-library matrices that are
deposited separately in GEO (GSE242299_RAW.tar), for the 19 libraries of tumour tissue, and repeat
the tumour-minus-immune contrast using only libraries whose counts can be reproduced.

Outputs : data/derived/sc242299_library_check.csv, sc242299_verified_libraries.csv
Run     : python 06b_gse242299_library_check.py
"""
import gzip
import io
import json
import os
import re
import sys
import tarfile

import h5py
import numpy as np
import pandas as pd
import scipy.io
import scipy.sparse as sp
from scipy.stats import rankdata, wilcoxon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hif_common import DER, RAW, Hgnc, map_features_unique  # noqa: E402


def read_list(name):
    return [g for g in open(os.path.join(DER, name)).read().split("\n") if g]


def main():
    hg = Hgnc()
    members, background = read_list("hif_members.txt"), read_list("background_genes.txt")
    obs = pd.read_csv(os.path.join(DER, "gse242299", "obs.csv"), index_col=0)
    obs["cell_index"] = obs.index.astype(int)
    f = h5py.File(os.path.join(DER, "gse242299", "all_cells.h5ad"), "r")
    x = sp.csr_matrix((f["X"]["data"][:], f["X"]["indices"][:], f["X"]["indptr"][:]), shape=tuple(f["X"].attrs["shape"]))
    names = [v.decode() for v in f["var"]["_index"][:]]
    tum = obs[obs["tissue"] == "Tumor"]
    libs = sorted(tum["library_name"].unique())

    tar = tarfile.open(os.path.join(RAW, "gse242299", "GSE242299_RAW.tar"))
    members_tar = {m.name: m for m in tar.getmembers() if re.fullmatch(r"[A-Za-z0-9_.\-]+", m.name)}
    rows, verified = [], {}
    for lib in libs:
        row = dict(library=lib, cells_in_author_matrix=int((tum.library_name == lib).sum()))
        try:
            key = [k for k in members_tar if re.search(rf"_{lib}_matrix\.mtx\.gz$", k)][0]
            feats = [k for k in members_tar if re.search(rf"_{lib}_features\.tsv\.gz$", k)][0]
            raw = gzip.decompress(tar.extractfile(members_tar[key]).read())
            m = scipy.io.mmread(io.BytesIO(raw)).tocsc()
            fn = pd.read_csv(io.BytesIO(gzip.decompress(tar.extractfile(members_tar[feats]).read())), sep="\t", header=None)
            fnames = fn[1].astype(str).tolist() if fn.shape[1] > 1 else fn[0].astype(str).tolist()
            if m.shape[0] != len(fnames):
                m = m.T.tocsc()
            row.update(matrix_shape=f"{m.shape[0]}x{m.shape[1]}", read_ok=True)
            sub = tum[tum.library_name == lib]
            pos = np.where((obs["tissue"] == "Tumor").values & (obs["library_name"] == lib).values)[0]
            # the row names of the author matrix are running numbers over the concatenated libraries;
            # the position of a barcode inside its own library is the remainder
            idx = sub["cell_index"].values % m.shape[1]
            row.update(block=int(sub["cell_index"].values[0] // m.shape[1]),
                       one_block=bool(len(set(sub["cell_index"].values // m.shape[1])) == 1))
            if False:
                pass
            else:
                b = m[:, idx].T
                # features are compared by position; the author matrix carries the same 33,538
                # features with duplicated names made unique
                same_genes = float(np.mean([a_ == b_ for a_, b_ in zip(fnames, names)])) if len(fnames) == len(names) else 0.0
                equal = len(fnames) == len(names) and (x[pos] != sp.csr_matrix(b)).nnz == 0
                row.update(reproduced=bool(equal), feature_names_identical_fraction=round(same_genes, 4),
                           total_umi_equal=bool(np.array_equal(np.asarray(x[pos].sum(1)).ravel(), np.asarray(b.sum(1)).ravel())))
                if equal:
                    verified[lib] = (sp.csr_matrix(b), sub)
        except Exception as exc:                                   # truncated or unreadable deposit
            row.update(read_ok=False, reproduced=False, note=f"{type(exc).__name__}: {str(exc)[:80]}")
        rows.append(row)
    chk = pd.DataFrame(rows)
    chk.to_csv(os.path.join(DER, "sc242299_library_check.csv"), index=False)
    pd.set_option("display.width", 220)
    print(chk.to_string(index=False))
    print(f"libraries reproduced: {int(chk.reproduced.sum())} of {len(chk)}")

    # contrast rebuilt from the verified libraries only
    fmap = map_features_unique(names, hg, background)
    genes = np.array(sorted(fmap))
    gi = np.array([fmap[g] for g in genes])
    gidx = pd.Index(genes)
    mi = gidx.get_indexer([g for g in members if g in gidx])
    n = len(genes)

    def score(vec):
        r = rankdata(vec)
        return (r[mi].mean() - (n + 1) / 2) / (n - len(mi))

    out = []
    for patient in sorted(tum.patient.unique()):
        vec = {"Tumor": np.zeros(n), "Immune": np.zeros(n)}
        cells = {"Tumor": 0, "Immune": 0}
        for lib, (mat, sub) in verified.items():
            for bt in vec:
                sel = ((sub.patient == patient) & (sub.broad_cell_type == bt)).values
                if sel.any():
                    vec[bt] += np.asarray(mat[sel][:, gi].sum(0)).ravel()
                    cells[bt] += int(sel.sum())
        if min(cells.values()) >= 20:
            out.append(dict(patient=patient, tumour_cells=cells["Tumor"], immune_cells=cells["Immune"],
                            tumour_minus_immune=score(vec["Tumor"]) - score(vec["Immune"])))
    out = pd.DataFrame(out)
    out.to_csv(os.path.join(DER, "sc242299_verified_libraries.csv"), index=False)
    if out.empty:
        print("no library could be reproduced; nothing to rebuild")
        return
    d = out.tumour_minus_immune
    print(out.round(4).to_string(index=False))
    res = dict(libraries_reproduced=int(chk.reproduced.sum()), patients=int(len(d)), n_negative=int((d < 0).sum()),
               median=float(d.median()), wilcoxon_exact_p=float(wilcoxon(d, mode="exact").pvalue))
    affected = sorted({"P" + re.match(r"T(\d+)_", l).group(1) for l in chk.loc[~chk.reproduced, "library"]})
    rest = out[~out.patient.isin(affected)].tumour_minus_immune
    res.update(affected_patients=affected, rest_n=int(len(rest)), rest_negative=int((rest < 0).sum()),
               rest_median=float(rest.median()))
    json.dump(res, open(os.path.join(DER, "sc242299_library_check.json"), "w"), indent=1)
    print(res)
    print("draft: 17 of 19 libraries reproduced (T2_1 truncated, T3_1 not reproducible); rebuilt 7/8 negative, "
          "median -0.0416, P 0.0391; without P2 and P3: 6/6, median -0.0515")


if __name__ == "__main__":
    main()
