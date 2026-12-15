"""Create the fixed train/test split over Hetionet CtD (treats) edges.

Run once. The split is written to disk and must never be regenerated with a
different seed, or the baseline and the model stop being comparable.
"""
import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = DATA / "splits"

SEED = 42
TEST_FRACTION = 0.20


def main() -> None:
    with gzip.open(DATA / "edges.sif.gz", "rt") as fh:
        edges = pd.read_csv(fh, sep="\t")

    ctd = edges[edges.metaedge == "CtD"].reset_index(drop=True)
    print(f"CtD edges: {len(ctd)}")

    shuffled = ctd.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n_test = round(len(shuffled) * TEST_FRACTION)
    test = shuffled.iloc[:n_test].reset_index(drop=True)
    train = shuffled.iloc[n_test:].reset_index(drop=True)

    SPLITS.mkdir(parents=True, exist_ok=True)
    train.to_csv(SPLITS / "train.tsv", sep="\t", index=False)
    test.to_csv(SPLITS / "test.tsv", sep="\t", index=False)

    print(f"train: {len(train)}   test: {len(test)}   seed: {SEED}")
    print(f"diseases represented in test: {test.target.nunique()}")
    print(f"diseases represented in train: {train.target.nunique()}")

    only_in_test = set(test.target) - set(train.target)
    print(f"diseases in test with NO train positive: {len(only_in_test)}")
    print("  (these are near zero-shot and get reported as their own slice)")

    print(f"\nwrote {SPLITS / 'train.tsv'}")
    print(f"wrote {SPLITS / 'test.tsv'}")


if __name__ == "__main__":
    main()
