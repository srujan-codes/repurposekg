"""Load Hetionet v1.0 and report its structure.

Day 1 goal: confirm nothing drops silently, and measure node degree,
which is the input to the day 2 baseline.
"""
import gzip
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
REPORTS = Path(__file__).resolve().parents[1] / "reports"
EXPECTED_NODES = 47031
EXPECTED_EDGES = 2250197


def load_nodes() -> pd.DataFrame:
    df = pd.read_csv(DATA / "nodes.tsv", sep="\t")
    print(f"nodes.tsv columns: {list(df.columns)}")
    print(f"nodes loaded: {len(df):,} (expected {EXPECTED_NODES:,})")
    return df


def load_edges() -> pd.DataFrame:
    with gzip.open(DATA / "edges.sif.gz", "rt") as fh:
        df = pd.read_csv(fh, sep="\t")
    print(f"edges columns: {list(df.columns)}")
    print(f"edges loaded: {len(df):,} (expected {EXPECTED_EDGES:,})")
    return df


def report_types(nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    kind_col = "kind" if "kind" in nodes.columns else nodes.columns[-1]
    print(f"\nnode types ({nodes[kind_col].nunique()}):")
    print(nodes[kind_col].value_counts().to_string())

    meta_col = "metaedge" if "metaedge" in edges.columns else edges.columns[1]
    print(f"\nedge types ({edges[meta_col].nunique()}):")
    print(edges[meta_col].value_counts().to_string())


def check_referential_integrity(nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    """Every edge endpoint must exist in the node table."""
    id_col = "id" if "id" in nodes.columns else nodes.columns[0]
    src_col, tgt_col = edges.columns[0], edges.columns[2]

    known = set(nodes[id_col])
    missing_src = ~edges[src_col].isin(known)
    missing_tgt = ~edges[tgt_col].isin(known)
    dropped = int((missing_src | missing_tgt).sum())

    print(f"\nedges with an endpoint missing from nodes.tsv: {dropped:,}")
    if dropped:
        print("sample of offending rows:")
        print(edges[missing_src | missing_tgt].head().to_string())


def degree_report(nodes: pd.DataFrame, edges: pd.DataFrame) -> None:
    id_col = "id" if "id" in nodes.columns else nodes.columns[0]
    kind_col = "kind" if "kind" in nodes.columns else nodes.columns[-1]
    src_col, tgt_col = edges.columns[0], edges.columns[2]

    endpoints = pd.concat([edges[src_col], edges[tgt_col]])
    degree = endpoints.value_counts().rename("degree")

    deg = nodes[[id_col, kind_col]].join(degree, on=id_col)
    deg["degree"] = deg["degree"].fillna(0).astype(int)

    REPORTS.mkdir(exist_ok=True)
    deg.to_csv(REPORTS / "node_degree.csv", index=False)

    for kind in ("Compound", "Disease"):
        subset = deg.loc[deg[kind_col] == kind, "degree"]
        if subset.empty:
            continue
        print(f"\n{kind} degree  n={len(subset):,}")
        print(f"  min {subset.min():,}   median {int(subset.median()):,}   "
              f"mean {subset.mean():.1f}   max {subset.max():,}")
        print(f"  isolated (degree 0): {(subset == 0).sum():,}")
        print("  top 5 by degree:")
        top = deg.loc[deg[kind_col] == kind].nlargest(5, "degree")
        print(top.to_string(index=False))


def main() -> None:
    nodes = load_nodes()
    edges = load_edges()
    report_types(nodes, edges)
    check_referential_integrity(nodes, edges)
    degree_report(nodes, edges)
    print(f"\nwrote {REPORTS / 'node_degree.csv'}")


if __name__ == "__main__":
    main()
