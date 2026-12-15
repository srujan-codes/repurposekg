"""Shared ranking evaluation, plus the degree-only baseline.

Day 3's model imports evaluate_ranking from here so that the model and the
baseline are scored by identical code. If the metric lives in two places it
will drift, and the comparison is the whole point of the project.
"""
import gzip
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = DATA / "splits"
REPORTS = ROOT / "reports"

KS = (1, 10, 50)


def load_graph() -> tuple[pd.DataFrame, pd.DataFrame]:
    with gzip.open(DATA / "edges.sif.gz", "rt") as fh:
        edges = pd.read_csv(fh, sep="\t")
    nodes = pd.read_csv(DATA / "nodes.tsv", sep="\t")
    return nodes, edges


def load_split() -> tuple[pd.DataFrame, pd.DataFrame]:
    train = pd.read_csv(SPLITS / "train.tsv", sep="\t")
    test = pd.read_csv(SPLITS / "test.tsv", sep="\t")
    return train, test


def known_positives(*frames: pd.DataFrame) -> dict[str, set[str]]:
    """Disease -> set of compounds known to treat it, across the given splits.

    Used for filtered ranking: other correct answers are removed from the
    candidate list so they do not push the test item down the ranking.
    """
    combined = pd.concat(frames)
    return {d: set(g.source) for d, g in combined.groupby("target")}


def evaluate_ranking(score_fn, test_pairs: pd.DataFrame,
                     positives: dict[str, set[str]]) -> pd.DataFrame:
    """Rank each held-out compound among all candidates for its disease.

    score_fn(disease_id) returns a pd.Series of scores indexed by compound id,
    higher is better. Ties are broken by the midpoint convention, which is
    neither optimistic nor pessimistic. This matters here: a degree baseline
    produces many exact ties, and optimistic tie handling would flatter it.
    """
    rows = []
    for disease, group in test_pairs.groupby("target"):
        scores = score_fn(disease)
        same_disease = positives.get(disease, set())
        for compound in group.source:
            others = list(same_disease - {compound})
            candidates = scores.drop(labels=others, errors="ignore")
            if compound not in candidates.index:
                continue
            value = candidates[compound]
            greater = int((candidates > value).sum())
            equal = int((candidates == value).sum())
            rank = greater + (equal + 1) / 2
            rows.append({
                "disease": disease,
                "compound": compound,
                "rank": rank,
                "n_candidates": len(candidates),
                "n_tied": equal,
            })

    per_pair = pd.DataFrame(rows)
    per_pair["rr"] = 1.0 / per_pair["rank"]
    for k in KS:
        per_pair[f"hit@{k}"] = (per_pair["rank"] <= k).astype(float)
    return per_pair


def summarise(per_pair: pd.DataFrame, label: str) -> pd.DataFrame:
    metric_cols = ["rr"] + [f"hit@{k}" for k in KS]

    micro = per_pair[metric_cols].mean()
    macro = per_pair.groupby("disease")[metric_cols].mean().mean()

    out = pd.DataFrame({"micro": micro, "macro": macro}).T
    out = out.rename(columns={"rr": "MRR"})
    out.index = [f"{label} ({i})" for i in out.index]

    print(f"\n{label}")
    print(f"  test pairs scored: {len(per_pair)}")
    print(f"  diseases covered:  {per_pair.disease.nunique()}")
    print(f"  median rank:       {per_pair['rank'].median():.1f}"
          f"  of {int(per_pair.n_candidates.median())} candidates")
    print(f"  mean tied-with:    {per_pair.n_tied.mean():.1f}")
    print(out.round(4).to_string())
    return out


def degree_scorer(nodes: pd.DataFrame, edges: pd.DataFrame):
    """Degree-only baseline.

    Degree is computed with every CtD edge removed, so no label information
    leaks into the score. Because the disease's own degree is constant across
    all candidates for a given disease, it cancels out of the ranking: the
    baseline reduces to one fixed list of compounds ordered by degree, used
    identically for every disease.
    """
    clean = edges[edges.metaedge != "CtD"]
    endpoints = pd.concat([clean.source, clean.target])
    degree = endpoints.value_counts()

    compounds = nodes.loc[nodes.kind == "Compound", "id"]
    compound_degree = compounds.map(degree).fillna(0)
    compound_degree.index = compounds.values

    def score_fn(_disease: str) -> pd.Series:
        return compound_degree

    return score_fn


def main() -> None:
    nodes, edges = load_graph()
    train, test = load_split()
    positives = known_positives(train, test)

    score_fn = degree_scorer(nodes, edges)
    per_pair = evaluate_ranking(score_fn, test, positives)

    REPORTS.mkdir(exist_ok=True)
    per_pair.to_csv(REPORTS / "baseline_degree_per_pair.csv", index=False)
    summary = summarise(per_pair, "degree baseline")
    summary.to_csv(REPORTS / "baseline_degree_summary.csv")

    print("\nworst 5 (highest rank) test pairs:")
    print(per_pair.nlargest(5, "rank")[["disease", "compound", "rank"]]
          .to_string(index=False))
    print(f"\nwrote {REPORTS / 'baseline_degree_summary.csv'}")


if __name__ == "__main__":
    main()
