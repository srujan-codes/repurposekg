"""Precompute everything the demo needs, so the app loads no graph at runtime.

The live Explainer holds eight dense 1,552 x 47,031 float64 blocks, about
4.7 GB, because it keeps a column for every node in the graph. Only the 137
disease columns are ever read. Slicing to those and using float32 takes this
to a few MB, small enough to commit and to run inside a 1 GB container.

Intermediate nodes for the explainer are precomputed too, for the top N
candidates per disease, since computing them needs the sparse matrices.

Run locally, commit the output, deploy.
"""
import json
import pickle
from pathlib import Path

import numpy as np

import explain
import pathcount

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "precomputed"
TOP_N = 25          # candidates per disease with stored intermediates
INTERMEDIATES = 3   # named nodes per candidate


def main():
    ex = explain.Explainer()

    diseases = [d for d in ex.diseases if d in ex.index]
    disease_cols = np.array([ex.index[d] for d in diseases])
    print(f"slicing {len(ex.per_metapath)} blocks to {len(diseases)} disease columns")

    blocks = {}
    for mp, block in ex.per_metapath.items():
        blocks[mp] = block[:, disease_cols].astype(np.float32)
    total = sum(b.nbytes for b in blocks.values())
    print(f"sliced size: {total/1e6:.1f} MB "
          f"(was {sum(b.nbytes for b in ex.per_metapath.values())/1e9:.2f} GB)")

    held_by_disease = {}
    for compound, disease in ex.held:
        held_by_disease.setdefault(disease, []).append(compound)

    print(f"computing intermediates for top {TOP_N} per disease...")
    intermediates = {}
    for i, disease in enumerate(diseases, 1):
        top = ex.rank(disease, top_n=TOP_N)
        for _, row in top.iterrows():
            nodes = ex.intermediates(row.compound, disease, row.top_metapath,
                                     top_n=INTERMEDIATES)
            if nodes:
                intermediates[f"{row.compound}|{disease}"] = [
                    {"name": n["name"], "kind": n["kind"]} for n in nodes]
        if i % 25 == 0:
            print(f"  {i}/{len(diseases)}")

    OUT.mkdir(exist_ok=True)
    payload = {
        "metapath_blocks": blocks,
        "metapaths": list(blocks),
        "compounds": ex.compounds.tolist(),
        "compound_names": [ex.name.get(c, c) for c in ex.compounds],
        "diseases": diseases,
        "disease_names": [ex.name.get(d, d) for d in diseases],
        "held_by_disease": held_by_disease,
        "intermediates": intermediates,
        "damping": ex.damping,
    }
    path = OUT / "demo_data.pkl"
    with open(path, "wb") as fh:
        pickle.dump(payload, fh, protocol=4)

    size = path.stat().st_size / 1e6
    print(f"\nwrote {path}  ({size:.1f} MB)")
    print(f"  {len(diseases)} diseases, {len(ex.compounds)} compounds")
    print(f"  {len(intermediates)} cached intermediate sets")
    if size > 90:
        print("  WARNING: over 90 MB, GitHub will complain. Reduce TOP_N.")


if __name__ == "__main__":
    main()
