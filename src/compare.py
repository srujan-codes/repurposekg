"""Paired bootstrap comparison between two scorers on the same pairs.

Comparing two marginal confidence intervals and checking whether they overlap
is a weak test and a common error. Two scorers evaluated on the same held-out
pairs produce a paired sample, so the pair-to-pair variation cancels and the
interval around the difference is much tighter than either marginal interval.

Usage:
    python src/compare.py reports/perpair/degree_valid.csv \\
                          reports/perpair/ComplEx_os200_neg32_valid.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

from evaluate import KS, N_BOOT

KEY = ["disease", "compound"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df.set_index(KEY).sort_index()


def paired_bootstrap(diff: np.ndarray, n_boot: int = N_BOOT,
                     seed: int = 42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, size=(n_boot, len(diff)), replace=True).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return float(diff.mean()), float(lo), float(hi)


def main() -> None:
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)

    a_path, b_path = sys.argv[1], sys.argv[2]
    a, b = load(a_path), load(b_path)

    common = a.index.intersection(b.index)
    print(f"A: {Path(a_path).stem}  ({len(a)} pairs)")
    print(f"B: {Path(b_path).stem}  ({len(b)} pairs)")
    print(f"paired on {len(common)} common pairs\n")
    if len(common) == 0:
        print("No overlap. Are these evaluated on the same split?")
        sys.exit(1)

    a, b = a.loc[common], b.loc[common]

    print(f"{'metric':<10} {'A':>8} {'B':>8} {'B - A':>9} "
          f"{'95% CI of difference':>26}  verdict")
    for col in ["auc", "rr"] + [f"hit@{k}" for k in KS]:
        if col not in a.columns or col not in b.columns:
            continue
        diff = b[col].to_numpy() - a[col].to_numpy()
        mean, lo, hi = paired_bootstrap(diff)
        verdict = ("B better" if lo > 0 else
                   "A better" if hi < 0 else
                   "indistinguishable")
        name = {"rr": "MRR", "auc": "AUC"}.get(col, col)
        print(f"{name:<10} {a[col].mean():>8.4f} {b[col].mean():>8.4f} "
              f"{mean:>+9.4f}   [{lo:>+8.4f}, {hi:>+8.4f}]  {verdict}")

    wins = int((b["rank"] < a["rank"]).sum())
    ties = int((b["rank"] == a["rank"]).sum())
    losses = len(common) - wins - ties
    print(f"\nper-pair ranks: B better on {wins}, A better on "
          f"{losses}, tied on {ties}")

    decided = wins + losses
    if decided:
        p = binomtest(wins, decided, 0.5).pvalue
        print(f"sign test on {decided} decided pairs: p = {p:.2e}"
              f"  ({'significant' if p < 0.05 else 'not significant'} at 0.05)")
    print("\nAn interval containing zero means the data cannot separate them.")
    print("Report that outcome rather than picking the higher mean.")


if __name__ == "__main__":
    main()
