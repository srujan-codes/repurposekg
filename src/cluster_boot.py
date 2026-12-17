"""Cluster bootstrap: resample diseases, not pairs.

The pair-level bootstrap in evaluate.py treats 114 test pairs as independent.
They are not: pairs sharing a disease share one score vector, so their results
are correlated and the pair-level interval is too narrow. The symptom was the
random scorer on test returning AUC 0.4466 with a 95% interval excluding 0.5,
which is impossible for a genuinely random scorer.

This resamples whole diseases with replacement, which respects the clustering.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate import KS, N_BOOT


def cluster_bootstrap(df, col, n_boot=N_BOOT, seed=42):
    rng = np.random.default_rng(seed)
    groups = [g[col].to_numpy() for _, g in df.groupby("disease")]
    k = len(groups)
    means = np.empty(n_boot)
    for i in range(n_boot):
        picked = rng.integers(0, k, size=k)
        means[i] = np.concatenate([groups[j] for j in picked]).mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(df[col].mean()), float(lo), float(hi)


def main():
    if len(sys.argv) < 2:
        print("usage: python src/cluster_boot.py <per_pair.csv> [more.csv ...]")
        sys.exit(1)

    for path in sys.argv[1:]:
        df = pd.read_csv(path)
        print(f"\n{Path(path).stem}   {len(df)} pairs in "
              f"{df.disease.nunique()} diseases")
        print(f"  {'metric':<8} {'mean':>8}  {'pair CI':>20}  {'cluster CI':>20}")
        for col in ["auc", "rr"] + [f"hit@{k}" for k in KS]:
            if col not in df.columns:
                continue
            rng = np.random.default_rng(42)
            vals = df[col].to_numpy()
            pm = rng.choice(vals, size=(N_BOOT, len(vals)), replace=True).mean(axis=1)
            plo, phi = np.percentile(pm, [2.5, 97.5])
            mean, clo, chi = cluster_bootstrap(df, col)
            name = {"rr": "MRR", "auc": "AUC"}.get(col, col)
            print(f"  {name:<8} {mean:>8.4f}  [{plo:>7.4f}, {phi:>7.4f}]  "
                  f"[{clo:>7.4f}, {chi:>7.4f}]")


if __name__ == "__main__":
    main()
