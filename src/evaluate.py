"""Shared ranking evaluation for every scorer in this project.

The model and the baselines must flow through this one code path. If the
metric lives in two places it will drift, and the comparison between them is
the entire point of the project.

Includes bootstrap confidence intervals, because with roughly a hundred test
pairs an MRR difference of 0.01 is not distinguishable from noise, and a
claim of "my model beat the baseline" without an interval is not a claim that
survives scrutiny.
"""
import gzip
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SPLITS = DATA / "splits"
REPORTS = ROOT / "reports"
PERPAIR = REPORTS / "perpair"

KS = (1, 10, 50)
N_BOOT = 2000


def load_graph() -> tuple[pd.DataFrame, pd.DataFrame]:
    with gzip.open(DATA / "edges.sif.gz", "rt") as fh:
        edges = pd.read_csv(fh, sep="\t")
    nodes = pd.read_csv(DATA / "nodes.tsv", sep="\t")
    return nodes, edges


def load_split(name: str) -> pd.DataFrame:
    """name is one of train, valid, test."""
    return pd.read_csv(SPLITS / f"{name}.tsv", sep="\t")


def all_known_positives() -> dict[str, set[str]]:
    """Disease -> every compound known to treat it, across all three splits.

    Used for filtered ranking: other correct answers are removed from the
    candidate list so a correct prediction is not pushed down the ranking by
    other correct answers. This reads test.tsv, but only as a filter mask, not
    as an evaluation target. The scores themselves never see it.
    """
    frames = [load_split(n) for n in ("train", "valid", "test")]
    combined = pd.concat(frames)
    return {d: set(g.source) for d, g in combined.groupby("target")}


def evaluate_ranking(score_fn, pairs: pd.DataFrame,
                     positives: dict[str, set[str]]) -> pd.DataFrame:
    """Rank each held-out compound among all candidates for its disease.

    score_fn(disease_id) returns a pd.Series of scores indexed by compound id,
    higher is better. Ties take the midpoint rank, which is neither optimistic
    nor pessimistic. This matters: a degree baseline produces many exact ties,
    and optimistic tie handling would flatter it.
    """
    rows = []
    for disease, group in pairs.groupby("target"):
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
            rows.append({
                "disease": disease,
                "compound": compound,
                "rank": greater + (equal + 1) / 2,
                "n_candidates": len(candidates),
                "n_tied": equal,
            })

    per_pair = pd.DataFrame(rows)
    per_pair["rr"] = 1.0 / per_pair["rank"]
    # AUC per pair: fraction of candidates ranked below the true positive.
    # 0.5 is chance, 1.0 is perfect. Uses the whole rank distribution rather
    # than only the top of it, so it has far more statistical power than MRR
    # or hit@k at small sample sizes.
    per_pair["auc"] = ((per_pair["n_candidates"] - per_pair["rank"])
                       / (per_pair["n_candidates"] - 1))
    for k in KS:
        per_pair[f"hit@{k}"] = (per_pair["rank"] <= k).astype(float)
    return per_pair


def bootstrap_ci(values: np.ndarray, n_boot: int = N_BOOT,
                 seed: int = 42) -> tuple[float, float]:
    """Percentile bootstrap 95% interval for the mean, resampling pairs."""
    rng = np.random.default_rng(seed)
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    means = rng.choice(values, size=(n_boot, n), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(per_pair: pd.DataFrame, label: str, quiet: bool = False) -> dict:
    metric_cols = ["rr", "auc"] + [f"hit@{k}" for k in KS]
    micro = per_pair[metric_cols].mean()
    macro = per_pair.groupby("disease")[metric_cols].mean().mean()
    lo, hi = bootstrap_ci(per_pair["rr"].to_numpy())
    auc_lo, auc_hi = bootstrap_ci(per_pair["auc"].to_numpy())

    result = {
        "label": label,
        "n_pairs": len(per_pair),
        "n_diseases": per_pair.disease.nunique(),
        "median_rank": float(per_pair["rank"].median()),
        "mean_tied": float(per_pair.n_tied.mean()),
        "AUC_micro": float(micro["auc"]),
        "AUC_micro_lo": auc_lo,
        "AUC_micro_hi": auc_hi,
        "AUC_macro": float(macro["auc"]),
        "MRR_micro": float(micro["rr"]),
        "MRR_micro_lo": lo,
        "MRR_micro_hi": hi,
        "MRR_macro": float(macro["rr"]),
    }
    for k in KS:
        result[f"hit@{k}_micro"] = float(micro[f"hit@{k}"])
        result[f"hit@{k}_macro"] = float(macro[f"hit@{k}"])

    if not quiet:
        print(f"\n{label}")
        print(f"  pairs {result['n_pairs']}   diseases {result['n_diseases']}   "
              f"median rank {result['median_rank']:.1f} of "
              f"{int(per_pair.n_candidates.median())}   "
              f"mean tied {result['mean_tied']:.1f}")
        print(f"  AUC  micro {result['AUC_micro']:.4f} "
              f"[{auc_lo:.4f}, {auc_hi:.4f}]   macro {result['AUC_macro']:.4f}"
              f"   (0.5 = chance)")
        print(f"  MRR  micro {result['MRR_micro']:.4f} "
              f"[{lo:.4f}, {hi:.4f}]   macro {result['MRR_macro']:.4f}")
        for k in KS:
            print(f"  hit@{k:<2} micro {result[f'hit@{k}_micro']:.4f}   "
                  f"macro {result[f'hit@{k}_macro']:.4f}")
    return result


def degree_scorer(nodes: pd.DataFrame, edges: pd.DataFrame):
    """Degree-only baseline.

    Degree is computed with every CtD edge removed, so no label information
    leaks in. Because a disease's own degree is constant across all its
    candidates, it cancels out of the ranking: this baseline emits one fixed
    list of compounds by degree, identical for every disease.
    """
    clean = edges[edges.metaedge != "CtD"]
    degree = pd.concat([clean.source, clean.target]).value_counts()
    compounds = nodes.loc[nodes.kind == "Compound", "id"]
    compound_degree = compounds.map(degree).fillna(0)
    compound_degree.index = compounds.values
    return lambda _disease: compound_degree


def random_scorer(nodes: pd.DataFrame, seed: int = 42):
    compounds = nodes.loc[nodes.kind == "Compound", "id"].to_numpy()
    rng = np.random.default_rng(seed)
    return lambda _disease: pd.Series(rng.random(len(compounds)), index=compounds)


def main() -> None:
    split_name = sys.argv[1] if len(sys.argv) > 1 else "valid"
    if split_name == "test":
        print("=" * 70)
        print("EVALUATING ON TEST. This should happen once, at the very end.")
        print("=" * 70)

    nodes, edges = load_graph()
    pairs = load_split(split_name)
    positives = all_known_positives()

    REPORTS.mkdir(exist_ok=True)
    PERPAIR.mkdir(exist_ok=True)
    rows = []
    for name, fn in [("random", random_scorer(nodes)),
                     ("degree", degree_scorer(nodes, edges))]:
        per_pair = evaluate_ranking(fn, pairs, positives)
        per_pair.to_csv(PERPAIR / f"{name}_{split_name}.csv", index=False)
        rows.append(summarise(per_pair, f"{name} baseline on {split_name}"))

    out = REPORTS / f"baselines_{split_name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
