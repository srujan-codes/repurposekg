"""Grounding check: does the retrieved evidence actually support the prediction?

An LLM asked to justify a prediction will produce a confident paragraph
whether or not the prediction is any good. So the rationale here is assembled
from facts that were actually computed or retrieved, and never invented:

  - the metapath that drove the score, named explicitly
  - the real intermediate nodes on that path, from the graph
  - the PubMed lift and the papers that were actually returned

Where the evidence does not support the prediction, that is stated. A
prediction with no supporting literature is a legitimate output, not a
failure to explain.

No LLM is called here. The rationale is template-assembled from verified
facts. An LLM layer could phrase this more fluently, but every sentence it
produced would need checking against these same facts, so the facts are the
product.
"""
from dataclasses import dataclass

import explain as explain_mod
import pubmed

CTD_LABELS = {
    "CrCtD": "a chemically similar compound already treats this disease",
    "CtDrD": "this compound already treats a related disease",
    "CcSEcC_tD": "a compound with a similar side-effect profile treats this disease",
}
BIO_LABELS = {
    "CbGaD": "this compound binds a gene associated with the disease",
    "CuGaD": "this compound upregulates a gene associated with the disease",
    "CdGaD": "this compound downregulates a gene associated with the disease",
    "CuGdD": "this compound upregulates a gene the disease downregulates",
    "CdGuD": "this compound downregulates a gene the disease upregulates",
}


@dataclass
class Grounded:
    compound: str
    disease: str
    score: float
    mechanism_claim: str
    graph_support: list
    ctd_share: float
    evidence: pubmed.Evidence
    caution: str

    def render(self) -> str:
        lines = [f"{self.compound} for {self.disease}  (score {self.score:.3f})"]
        lines.append(f"  why ranked: {self.mechanism_claim}")
        if self.graph_support:
            via = ", ".join(f"{n['kind']} {n['name']}" for n in self.graph_support[:3])
            lines.append(f"  graph path via: {via}")
        else:
            lines.append("  graph path via: (no named intermediates for this metapath)")
        lines.append(f"  label-adjacency share of score: {self.ctd_share:.0%}")
        lines.append(f"  literature: {self.evidence.verdict}")
        for a in self.evidence.abstracts[:2]:
            lines.append(f"    [{a['year']}] {a['title'][:80]}")
            lines.append(f"      {a['url']}")
        if self.caution:
            lines.append(f"  CAUTION: {self.caution}")
        return "\n".join(lines)


def ground(explainer, compound_id, disease_id, fetch=True) -> Grounded:
    e = explainer.explain(compound_id, disease_id)
    mp = e["top_metapath"]
    claim = CTD_LABELS.get(mp) or BIO_LABELS.get(mp) or f"metapath {mp}"

    cautions = []
    if e["ctd_routing"]:
        cautions.append(
            "ranked mainly by similarity to existing treatments; this "
            "concerns where the score came from, not whether the drug works")
    if e["ctd_share_of_score"] > 0.5:
        cautions.append(
            f"{e['ctd_share_of_score']:.0%} of the score comes from paths "
            "through known treatment edges")
    if not e["intermediates"]:
        cautions.append("no concrete intermediate nodes could be named")

    ev = (pubmed.fetch_evidence(e["compound"], e["disease"]) if fetch
          else pubmed.Evidence(e["compound"], e["disease"]))

    if fetch and not ev.error:
        if ev.joint_hits == 0:
            cautions.append("no papers co-mention this pair")
        elif ev.lift < 2:
            cautions.append(
                "the pair is co-mentioned no more often than two unrelated "
                "popular terms would be")

    return Grounded(
        compound=e["compound"], disease=e["disease"], score=e["score"],
        mechanism_claim=claim,
        graph_support=e["intermediates"],
        ctd_share=e["ctd_share_of_score"],
        evidence=ev,
        caution="; ".join(cautions),
    )


def main():
    ex = explain_mod.Explainer()
    disease = "Disease::DOID:1612"
    top = ex.rank(disease, top_n=5)

    print(f"grounded rationales for {ex.name[disease]}\n" + "=" * 70)
    for _, row in top.iterrows():
        print()
        print(ground(ex, row.compound, disease).render())


if __name__ == "__main__":
    main()
