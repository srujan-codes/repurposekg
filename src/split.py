"""Create the fixed train/validation/test split over Hetionet CtD edges.

Run once. The seed is fixed and must not change, or results stop being
comparable across runs.

The validation set exists so that hyperparameter choices are made without
looking at test. Any tuning decision made by looking at test performance
fits the test set to your decisions, and the final number then reports how
long you tuned rather than how well the model generalises.

RULE: test.tsv is opened exactly once, for the final reported evaluation.
Nothing in the sweep touches it.
"""
import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = DATA / "splits"

SEED = 42
TRAIN_FRACTION = 0.70
VALID_FRACTION = 0.15
# test gets the remainder


def main() -> None:
    with gzip.open(DATA / "edges.sif.gz", "rt") as fh:
        edges = pd.read_csv(fh, sep="\t")

    ctd = edges[edges.metaedge == "CtD"].reset_index(drop=True)
    print(f"CtD edges: {len(ctd)}")

    shuffled = ctd.sample(frac=1.0, random_state=SEED).reset_index(drop=True)
    n_train = round(len(shuffled) * TRAIN_FRACTION)
    n_valid = round(len(shuffled) * VALID_FRACTION)

    train = shuffled.iloc[:n_train].reset_index(drop=True)
    valid = shuffled.iloc[n_train:n_train + n_valid].reset_index(drop=True)
    test = shuffled.iloc[n_train + n_valid:].reset_index(drop=True)

    SPLITS.mkdir(parents=True, exist_ok=True)
    train.to_csv(SPLITS / "train.tsv", sep="\t", index=False)
    valid.to_csv(SPLITS / "valid.tsv", sep="\t", index=False)
    test.to_csv(SPLITS / "test.tsv", sep="\t", index=False)

    print(f"\nseed: {SEED}")
    for name, frame in [("train", train), ("valid", valid), ("test", test)]:
        no_train = len(set(frame.target) - set(train.target)) if name != "train" else 0
        print(f"{name:>6}: {len(frame):>4} pairs   "
              f"{frame.target.nunique():>3} diseases   "
              f"{no_train:>2} with no train positive")

    assert not (set(zip(train.source, train.target))
                & set(zip(test.source, test.target)))
    assert not (set(zip(valid.source, valid.target))
                & set(zip(test.source, test.target)))
    print("\noverlap checks passed")

    print(f"\nwrote {SPLITS}/train.tsv, valid.tsv, test.tsv")
    print("REMINDER: test.tsv is for the final evaluation only.")


if __name__ == "__main__":
    main()
