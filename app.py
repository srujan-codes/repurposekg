"""RepurposeKG demo.

Deliberately not just a ranked list. The evaluation behind this system found
that most of its ranking performance comes from paths through known treatment
edges rather than from biology, so the interface exposes that per candidate
and lets the user filter on it. A candidate ranked only because it resembles
an existing drug is a weak repurposing hypothesis, and the user should be
able to see which ones those are.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import pandas as pd
import streamlit as st

import explain as explain_mod
import ground as ground_mod

st.set_page_config(page_title="RepurposeKG", layout="wide")

_data = Path(__file__).parent / "data"
_needed = ["edges.sif.gz", "nodes.tsv", "splits/train.tsv", "splits/valid.tsv", "splits/test.tsv"]
if [f for f in _needed if not (_data / f).exists()]:
    st.error("Data files are missing. Run `python src/download_data.py` and then `python src/split.py`, then reload.")
    st.stop()


@st.cache_resource(show_spinner="Building graph matrices...")
def get_explainer():
    return explain_mod.Explainer()


@st.cache_data(show_spinner=False)
def get_ranking(disease_id, top_n):
    return get_explainer().rank(disease_id, top_n=top_n)


@st.cache_data(show_spinner="Querying PubMed...")
def get_evidence(compound_id, disease_id):
    g = ground_mod.ground(get_explainer(), compound_id, disease_id)
    return {
        "claim": g.mechanism_claim,
        "support": g.graph_support,
        "ctd_share": g.ctd_share,
        "verdict": g.evidence.verdict,
        "lift": g.evidence.lift,
        "joint": g.evidence.joint_hits,
        "abstracts": g.evidence.abstracts,
        "caution": g.caution,
    }


ex = get_explainer()

st.title("RepurposeKG")
st.caption(
    "Drug repurposing candidates from the Hetionet knowledge graph, with each "
    "prediction traced to the graph path that produced it. "
    "**This is not a discovery tool and no output here is a claim about biology.**")

with st.expander("How well does this actually work?"):
    st.markdown("""
Measured on 114 held-out compound-disease pairs:

| scorer | AUC | hit@50 |
|---|---|---|
| random | 0.505 | 0.035 |
| degree only | 0.797 | 0.219 |
| this system (DWPC) | **0.946** | **0.614** |

But an ablation found most of that gain comes from three metapaths that route
through *known treatment edges* - essentially "a similar drug already treats
this disease." Remove them and performance drops to 0.746, statistically
indistinguishable from ranking drugs by how well connected they are.

That is why every candidate below shows a **label-adjacency share**. High
means the system ranked it by resemblance to an existing treatment. Low means
the ranking came from mechanistic paths, which is more interesting and also
less reliable: those paths cover only 30% of the compound pool.
""")

diseases = sorted(
    [(ex.name[d], d) for d in ex.diseases if d in ex.index],
    key=lambda x: x[0])

col1, col2, col3 = st.columns([3, 1, 1])
with col1:
    label = st.selectbox("Disease", [d[0] for d in diseases],
                         index=[d[0] for d in diseases].index("breast cancer")
                         if any(d[0] == "breast cancer" for d in diseases) else 0)
with col2:
    top_n = st.number_input("Candidates", 5, 50, 15, step=5)
with col3:
    max_ctd = st.slider("Max label-adjacency", 0.0, 1.0, 1.0, 0.05,
                        help="Filter out candidates ranked mainly by "
                             "similarity to existing treatments")

disease_id = dict(diseases)[label]
ranked = get_ranking(disease_id, 200)
shown = ranked[ranked.ctd_share <= max_ctd].head(top_n)

if shown.empty:
    st.warning("No candidates below that label-adjacency threshold. "
               "Raise the slider.")
    st.stop()

st.markdown(f"### {len(shown)} candidates for {label}")
if max_ctd < 1.0:
    st.caption(f"Filtered from {len(ranked.head(top_n))} to {len(shown)} by "
               f"label-adjacency <= {max_ctd:.0%}")

table = shown[["name", "score", "top_metapath", "ctd_share",
               "held_out_positive"]].copy()
table.columns = ["compound", "score", "top metapath", "label-adjacency",
                 "known treatment (held out)"]
table["score"] = table["score"].round(3)
table["label-adjacency"] = (table["label-adjacency"] * 100).round(0).astype(int).astype(str) + "%"
st.dataframe(table, use_container_width=True, hide_index=True)

st.markdown("### Inspect a candidate")
pick = st.selectbox("Compound", shown.name.tolist())
row = shown[shown.name == pick].iloc[0]

if st.button("Fetch evidence", type="primary"):
    ev = get_evidence(row.compound, disease_id)

    left, right = st.columns(2)
    with left:
        st.markdown("**Graph reasoning**")
        st.write(f"Why ranked: {ev['claim']}")
        if ev["support"]:
            for n in ev["support"][:3]:
                st.write(f"- {n['kind']}: {n['name']}")
        else:
            st.write("No named intermediates for this metapath.")
        st.metric("Label-adjacency share", f"{ev['ctd_share']:.0%}")

    with right:
        st.markdown("**Literature**")
        st.write(ev["verdict"])
        st.caption(
            f"{ev['joint']} papers co-mention the pair; lift {ev['lift']:.1f}x "
            "over what term frequency alone predicts. Lift near 1 means the "
            "two terms appear together no more than chance.")
        for a in ev["abstracts"][:3]:
            st.markdown(f"[{a['year']}] [{a['title'][:90]}]({a['url']})")

    if ev["caution"]:
        st.warning(f"**Caution:** {ev['caution']}")

st.divider()
st.caption(
    "Hetionet v1.0 (2016 snapshot, 47,031 nodes, 2,250,197 edges). Labels from "
    "PharmacotherapyDB. 1,165 of 1,552 compounds carry no label in either "
    "direction, so for most candidates the system is extrapolating. "
    "Prior art: Rephetio (Himmelstein et al. 2017), TxGNN (Zitnik lab 2024).")
