"""Degree-weighted path counts (DWPC) over Hetionet metapaths.

No training. Each metapath score is a chain of sparse matrix products where
every step is divided by node degree raised to `damping`, so that hub nodes
do not dominate simply by sitting on more paths. Setting damping to 0 gives
raw path counts, which largely reproduce the degree baseline; that is the
point of the comparison.

This is a simplified version of the method Himmelstein et al. used for
Project Rephetio on this same dataset.
"""
import sys

import numpy as np
import pandas as pd
from scipy import sparse

from evaluate import (PERPAIR, REPORTS, all_known_positives, evaluate_ranking,
                      load_graph, load_split, summarise)

# Metapaths from Compound to Disease. Each entry is a list of (metaedge,
# reverse) steps. reverse=True traverses the edge backwards.
METAPATHS = {
    "CbGaD":  [("CbG", False), ("DaG", True)],    # binds gene, gene assoc disease
    "CuGaD":  [("CuG", False), ("DaG", True)],    # upregulates gene
    "CdGaD":  [("CdG", False), ("DaG", True)],    # downregulates gene
    "CuGdD":  [("CuG", False), ("DdG", True)],    # up gene, disease downregs
    "CdGuD":  [("CdG", False), ("DuG", True)],    # down gene, disease upregs
    "CrCtD":  [("CrC", False), ("CtD", False)],   # similar compound treats
    "CtDrD":  [("CtD", False), ("DrD", False)],   # treats similar disease
    "CcSEcC_tD": [("CcSE", False), ("CcSE", True), ("CtD", False)],
}

DAMPINGS = [0.0, 0.2, 0.4, 0.6]


def build_matrices(nodes, edges, exclude_pairs):
    """Sparse adjacency per metaedge, with held-out CtD pairs removed."""
    index = {nid: i for i, nid in enumerate(nodes.id)}
    n = len(index)

    ctd = edges[edges.metaedge == "CtD"]
    drop = ctd.index[[(s, t) in exclude_pairs
                      for s, t in zip(ctd.source, ctd.target)]]
    kept = edges.drop(index=drop)
    print(f"edges: {len(kept):,} ({len(drop)} held-out CtD removed)")

    mats = {}
    for metaedge, group in kept.groupby("metaedge"):
        rows = group.source.map(index).to_numpy()
        cols = group.target.map(index).to_numpy()
        data = np.ones(len(group), dtype=np.float64)
        mats[metaedge] = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    return mats, index


def degree_normalise(mat, damping):
    """Divide each entry by (row degree * col degree) ** damping."""
    if damping == 0:
        return mat
    out_deg = np.asarray(mat.sum(axis=1)).ravel()
    in_deg = np.asarray(mat.sum(axis=0)).ravel()
    with np.errstate(divide="ignore", invalid="ignore"):
        out_w = np.where(out_deg > 0, out_deg ** -damping, 0.0)
        in_w = np.where(in_deg > 0, in_deg ** -damping, 0.0)
    return sparse.diags(out_w) @ mat @ sparse.diags(in_w)


def dwpc(mats, steps, damping):
    """Degree-weighted path count matrix for one metapath."""
    result = None
    for metaedge, reverse in steps:
        if metaedge not in mats:
            return None
        mat = mats[metaedge].T if reverse else mats[metaedge]
        mat = degree_normalise(mat.astype(np.float64), damping)
        result = mat if result is None else result @ mat
    return result


def build_scorer(nodes, edges, exclude_pairs, damping, verbose=False):
    mats, index = build_matrices(nodes, edges, exclude_pairs)
    compounds = nodes.loc[nodes.kind == "Compound", "id"].to_numpy()
    comp_idx = np.array([index[c] for c in compounds])

    totals = np.zeros((len(compounds), len(index)))
    used = []
    for name, steps in METAPATHS.items():
        mat = dwpc(mats, steps, damping)
        if mat is None:
            continue
        block = np.asarray(mat[comp_idx].todense())
        # log1p keeps one high-count metapath from swamping the sum
        totals += np.log1p(block)
        used.append(name)
    if verbose:
        print(f"metapaths used ({len(used)}): {', '.join(used)}")

    def score_fn(disease):
        if disease not in index:
            return pd.Series(-np.inf, index=compounds, dtype=float)
        return pd.Series(totals[:, index[disease]], index=compounds)

    return score_fn


def main():
    split_name = sys.argv[1] if len(sys.argv) > 1 else "valid"
    if split_name == "test":
        print("=" * 70)
        print("EVALUATING ON TEST. Only after damping is chosen on validation.")
        print("=" * 70)

    nodes, edges = load_graph()
    pairs = load_split(split_name)
    positives = all_known_positives()

    # Hold out both valid and test from the graph so the scorer never sees
    # the labels it is scored on, regardless of which split is passed.
    held = set()
    for name in ("valid", "test"):
        df = load_split(name)
        held |= set(zip(df.source, df.target))

    PERPAIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for damping in DAMPINGS:
        print(f"\n--- damping {damping} ---")
        fn = build_scorer(nodes, edges, held, damping, verbose=(damping == DAMPINGS[0]))
        per_pair = evaluate_ranking(fn, pairs, positives)
        per_pair.to_csv(PERPAIR / f"dwpc_d{damping}_{split_name}.csv", index=False)
        res = summarise(per_pair, f"DWPC damping={damping} on {split_name}")
        res["damping"] = damping
        rows.append(res)

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / f"dwpc_{split_name}.csv", index=False)
    print("\nsummary (AUC is the metric with power at this sample size):")
    print(out[["damping", "AUC_micro", "AUC_micro_lo", "AUC_micro_hi",
               "MRR_micro", "hit@50_micro"]].round(4).to_string(index=False))
    print(f"\nreference: random AUC 0.4922, degree AUC 0.7401")
    print(f"wrote {REPORTS / f'dwpc_{split_name}.csv'}")


if __name__ == "__main__":
    main()
