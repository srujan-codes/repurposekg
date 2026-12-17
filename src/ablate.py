"""Ablation: how much of the DWPC score comes from CtD-routing metapaths?

Three of the eight metapaths (CrCtD, CtDrD, CcSEcC_tD) traverse known
treatment edges. They are legitimate Rephetio features, but if they carry
nearly all the signal then the scorer is doing nearest-neighbour lookup over
known treatments rather than reasoning through biology. Either answer is
reportable; not knowing is not.
"""
import pandas as pd

import pathcount
from evaluate import (PERPAIR, REPORTS, all_known_positives, evaluate_ranking,
                      load_graph, load_split, summarise)

DAMPING = 0.4
CTD_ROUTING = {"CrCtD", "CtDrD", "CcSEcC_tD"}
ALL = set(pathcount.METAPATHS)

VARIANTS = {
    "all 8 metapaths": ALL,
    "biology only (no CtD-routing)": ALL - CTD_ROUTING,
    "CtD-routing only": CTD_ROUTING,
}


def main():
    nodes, edges = load_graph()
    valid = load_split("valid")
    positives = all_known_positives()

    held = set()
    for name in ("valid", "test"):
        df = load_split(name)
        held |= set(zip(df.source, df.target))

    original = pathcount.METAPATHS
    rows = []
    try:
        for label, keep in VARIANTS.items():
            pathcount.METAPATHS = {k: v for k, v in original.items() if k in keep}
            print(f"\n--- {label} ({len(pathcount.METAPATHS)} metapaths) ---")
            fn = pathcount.build_scorer(nodes, edges, held, DAMPING)
            per_pair = evaluate_ranking(fn, valid, positives)
            slug = label.split()[0].lower()
            per_pair.to_csv(PERPAIR / f"ablate_{slug}_valid.csv", index=False)
            res = summarise(per_pair, label)
            res["variant"] = label
            rows.append(res)
    finally:
        pathcount.METAPATHS = original

    out = pd.DataFrame(rows)
    out.to_csv(REPORTS / "ablation_valid.csv", index=False)
    print("\n" + "=" * 70)
    print(out[["variant", "AUC_micro", "AUC_micro_lo", "AUC_micro_hi",
               "MRR_micro", "hit@50_micro"]].round(4).to_string(index=False))
    print("\nreference: random 0.4922, degree 0.7401, all-8 DWPC 0.8909")
    print("\nIf 'biology only' collapses toward the degree baseline, the")
    print("scorer is mostly recalling known treatments of similar entities.")


if __name__ == "__main__":
    main()
