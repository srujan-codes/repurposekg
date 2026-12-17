"""Per-metapath score breakdown and concrete path extraction.

pathcount.build_scorer returns a single summed score, which is enough to
evaluate but useless for explanation. This module returns the contribution of
each metapath separately, plus the actual intermediate nodes on the highest
weighted paths, so a rationale can cite something that exists in the graph
rather than something an LLM found plausible.
"""
import numpy as np
import pandas as pd
from scipy import sparse

import pathcount
from evaluate import load_graph, load_split

CTD_ROUTING = {"CrCtD", "CtDrD", "CcSEcC_tD"}
DAMPING = 0.4


class Explainer:
    def __init__(self, damping=DAMPING):
        nodes, edges = load_graph()
        self.nodes = nodes
        self.name = dict(zip(nodes.id, nodes.name))
        self.kind = dict(zip(nodes.id, nodes.kind))

        held = set()
        for split in ("valid", "test"):
            df = load_split(split)
            held |= set(zip(df.source, df.target))
        self.held = held

        self.mats, self.index = pathcount.build_matrices(nodes, edges, held)
        self.rev = {i: nid for nid, i in self.index.items()}
        self.damping = damping

        self.compounds = nodes.loc[nodes.kind == "Compound", "id"].to_numpy()
        self.comp_idx = np.array([self.index[c] for c in self.compounds])

        self.per_metapath = {}
        for mp, steps in pathcount.METAPATHS.items():
            mat = pathcount.dwpc(self.mats, steps, damping)
            if mat is not None:
                self.per_metapath[mp] = np.asarray(
                    np.log1p(mat[self.comp_idx].todense()))

        self.diseases = nodes.loc[nodes.kind == "Disease", "id"].tolist()

    def rank(self, disease, top_n=15):
        """Ranked compounds with the per-metapath breakdown behind each."""
        if disease not in self.index:
            raise KeyError(f"unknown disease: {disease}")
        col = self.index[disease]

        contrib = {mp: block[:, col] for mp, block in self.per_metapath.items()}
        total = np.sum(list(contrib.values()), axis=0)

        df = pd.DataFrame({"compound": self.compounds, "score": total})
        for mp, vals in contrib.items():
            df[mp] = vals
        df["name"] = df.compound.map(self.name)

        mp_cols = list(contrib)
        ctd_cols = [c for c in mp_cols if c in CTD_ROUTING]
        bio_cols = [c for c in mp_cols if c not in CTD_ROUTING]
        df["ctd_share"] = np.where(
            df.score > 0, df[ctd_cols].sum(axis=1) / df.score.replace(0, np.nan), 0)
        df["bio_score"] = df[bio_cols].sum(axis=1)
        df["top_metapath"] = df[mp_cols].idxmax(axis=1)

        known = {c for c, d in self.held if d == disease}
        df["held_out_positive"] = df.compound.isin(known)

        return df.nlargest(top_n, "score").reset_index(drop=True)

    def intermediates(self, compound, disease, metapath, top_n=5):
        """The actual intermediate nodes on a two-step metapath.

        Returns the nodes where both legs are non-zero, weighted by the
        product, so the rationale can name real entities.
        """
        steps = pathcount.METAPATHS[metapath]
        if len(steps) != 2:
            return []
        if compound not in self.index or disease not in self.index:
            return []

        (e1, r1), (e2, r2) = steps
        if e1 not in self.mats or e2 not in self.mats:
            return []

        m1 = self.mats[e1].T if r1 else self.mats[e1]
        m2 = self.mats[e2].T if r2 else self.mats[e2]
        m1 = pathcount.degree_normalise(m1.astype(np.float64), self.damping)
        m2 = pathcount.degree_normalise(m2.astype(np.float64), self.damping)

        leg1 = np.asarray(m1[self.index[compound]].todense()).ravel()
        leg2 = np.asarray(m2[:, self.index[disease]].todense()).ravel()
        weight = leg1 * leg2

        out = []
        for i in np.argsort(weight)[::-1][:top_n]:
            if weight[i] <= 0:
                break
            nid = self.rev[i]
            out.append({"id": nid, "name": self.name.get(nid, nid),
                        "kind": self.kind.get(nid, "?"),
                        "weight": float(weight[i])})
        return out

    def explain(self, compound, disease, metapath=None):
        """Plain-language description of why a pair scored, with real nodes."""
        row = self.rank(disease, top_n=len(self.compounds))
        row = row[row.compound == compound]
        if row.empty:
            return {"error": "compound not scored"}
        row = row.iloc[0]
        mp = metapath or row.top_metapath

        return {
            "compound": self.name.get(compound, compound),
            "disease": self.name.get(disease, disease),
            "score": float(row.score),
            "top_metapath": mp,
            "ctd_routing": mp in CTD_ROUTING,
            "ctd_share_of_score": float(row.ctd_share),
            "intermediates": self.intermediates(compound, disease, mp),
        }


def main():
    ex = Explainer()
    disease = "Disease::DOID:1612"  # breast cancer
    print(f"disease: {ex.name[disease]}\n")

    top = ex.rank(disease, top_n=10)
    cols = ["name", "score", "top_metapath", "ctd_share", "held_out_positive"]
    print(top[cols].round(3).to_string(index=False))

    print("\n" + "=" * 60)
    for _, r in top.head(3).iterrows():
        e = ex.explain(r.compound, disease)
        print(f"\n{e['compound']}  score {e['score']:.2f}")
        print(f"  top metapath: {e['top_metapath']}"
              f"{'  (routes through known treatments)' if e['ctd_routing'] else ''}")
        print(f"  CtD-routing share of score: {e['ctd_share_of_score']:.0%}")
        if e["intermediates"]:
            print("  via:")
            for n in e["intermediates"][:3]:
                print(f"    {n['kind']}: {n['name']}  (w={n['weight']:.4f})")
        else:
            print("  (no two-step intermediates for this metapath)")


if __name__ == "__main__":
    main()
