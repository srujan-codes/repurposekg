"""RepurposeKG demo.

Loads precomputed metapath scores (precomputed/demo_data.pkl, 7 MB) rather
than building the graph at runtime, so it fits in a small container. Rebuild
with: python src/precompute.py

Deliberately not just a ranked list. The evaluation behind this system found
that most of its ranking performance comes from paths through known treatment
edges rather than from biology, so the interface exposes that per candidate
and lets the user filter on it.
"""
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

import pubmed

CTD_ROUTING = {"CrCtD", "CtDrD", "CcSEcC_tD"}
CLAIMS = {
    "CrCtD": "a chemically similar compound already treats this disease",
    "CtDrD": "this compound already treats a related disease",
    "CcSEcC_tD": "a compound with a similar side-effect profile treats this disease",
    "CbGaD": "this compound binds a gene associated with the disease",
    "CuGaD": "this compound upregulates a gene associated with the disease",
    "CdGaD": "this compound downregulates a gene associated with the disease",
    "CuGdD": "this compound upregulates a gene the disease downregulates",
    "CdGuD": "this compound downregulates a gene the disease upregulates",
}

st.set_page_config(page_title="RepurposeKG", layout="wide")


@st.cache_resource(show_spinner="Loading precomputed scores...")
def load():
    path = ROOT / "precomputed" / "demo_data.pkl"
    if not path.exists():
        st.error("precomputed/demo_data.pkl is missing. "
                 "Run `python src/precompute.py` and commit the result.")
        st.stop()
    with open(path, "rb") as fh:
        return pickle.load(fh)


D = load()
MPS = D["metapaths"]
CTD_COLS = [m for m in MPS if m in CTD_ROUTING]


@st.cache_data(show_spinner=False)
def rank(disease_id, top_n):
    j = D["diseases"].index(disease_id)
    cols = {mp: D["metapath_blocks"][mp][:, j] for mp in MPS}
    total = np.sum(list(cols.values()), axis=0)

    df = pd.DataFrame({
        "compound": D["compounds"],
        "name": D["compound_names"],
        "score": total,
    })
    for mp, v in cols.items():
        df[mp] = v

    ctd = df[CTD_COLS].sum(axis=1)
    df["ctd_share"] = np.where(df.score > 0, ctd / df.score.replace(0, np.nan), 0)
    df["top_metapath"] = df[MPS].idxmax(axis=1)
    held = set(D["held_by_disease"].get(disease_id, []))
    df["held_out_positive"] = df.compound.isin(held)
    return df.nlargest(top_n, "score").reset_index(drop=True)


@st.cache_data(show_spinner="Querying PubMed...")
def evidence(compound_name, disease_name):
    ev = pubmed.fetch_evidence(compound_name, disease_name)
    return {"verdict": ev.verdict, "lift": ev.lift, "joint": ev.joint_hits,
            "abstracts": ev.abstracts, "error": ev.error}


st.title("RepurposeKG")
st.caption(
    "Drug repurposing candidates from the Hetionet knowledge graph, with each "
    "prediction traced to the graph path that produced it. "
    "**Not a discovery tool. No output here is a claim about biology.**")

with st.expander("How well does this actually work?"):
    st.markdown("""
Measured on 114 held-out compound-disease pairs:

| scorer | AUC | hit@50 |
|---|---|---|
| random | 0.505 | 0.035 |
| degree only | 0.797 | 0.219 |
| this system (DWPC) | **0.946** | **0.614** |

An ablation found most of that gain comes from three metapaths that route
through *known treatment edges*, essentially "a similar drug already treats
this disease." Remove them and performance drops to 0.746, which is
statistically indistinguishable from ranking drugs by how well connected
they are.

That is why every candidate shows a **label-adjacency share**. High means it
was ranked by resemblance to an existing treatment. Low means the ranking
came from mechanistic paths, which is more interesting and also less
reliable, since those paths cover only 30% of the compound pool.

Full method and caveats: see the README.
""")

names = D["disease_names"]
default = names.index("breast cancer") if "breast cancer" in names else 0

c1, c2, c3 = st.columns([3, 1, 1])
with c1:
    label = st.selectbox("Disease", names, index=default)
with c2:
    top_n = st.number_input("Candidates", 5, 50, 15, step=5)
with c3:
    max_ctd = st.slider("Max label-adjacency", 0.0, 1.0, 1.0, 0.05,
                        help="Filter out candidates ranked mainly by "
                             "similarity to existing treatments")

disease_id = D["diseases"][names.index(label)]
ranked = rank(disease_id, 200)
shown = ranked[ranked.ctd_share <= max_ctd].head(int(top_n))

if shown.empty:
    st.warning("No candidates below that threshold. Raise the slider.")
    st.stop()

st.markdown(f"### {len(shown)} candidates for {label}")
if max_ctd < 1.0:
    st.caption(f"Label-adjacency filter at {max_ctd:.0%} removed "
               f"{len(ranked.head(int(top_n))) - len(shown)} of the top "
               f"{int(top_n)}")

table = shown[["name", "score", "top_metapath", "ctd_share",
               "held_out_positive"]].copy()
table.columns = ["compound", "score", "top metapath", "label-adjacency",
                 "known treatment (held out)"]
table["score"] = table["score"].round(3)
table["label-adjacency"] = (table["label-adjacency"] * 100).round().astype(int).astype(str) + "%"
st.dataframe(table, width='stretch', hide_index=True)

st.markdown("### Inspect a candidate")
pick = st.selectbox("Compound", shown.name.tolist())
row = shown[shown.name == pick].iloc[0]

left, right = st.columns(2)
with left:
    st.markdown("**Graph reasoning**")
    st.write(f"Why ranked: {CLAIMS.get(row.top_metapath, row.top_metapath)}")
    nodes = D["intermediates"].get(f"{row.compound}|{disease_id}", [])
    if nodes:
        for n in nodes:
            st.write(f"- {n['kind']}: {n['name']}")
    else:
        st.write("No named intermediates cached for this candidate.")
    st.metric("Label-adjacency share", f"{row.ctd_share:.0%}")
    if row.ctd_share > 0.5:
        st.warning("Ranked mainly by similarity to existing treatments. "
                   "This concerns where the score came from, not whether "
                   "the drug works.")

with right:
    st.markdown("**Literature**")
    if st.button("Fetch PubMed evidence", type="primary"):
        ev = evidence(row["name"], label)
        if ev["error"]:
            st.error(f"PubMed lookup failed: {ev['error']}")
        else:
            st.write(ev["verdict"])
            st.caption(
                f"{ev['joint']} papers co-mention the pair; lift "
                f"{ev['lift']:.1f}x over what term frequency alone predicts. "
                "Lift near 1 means they appear together no more than chance.")
            for a in ev["abstracts"][:3]:
                st.markdown(f"[{a['year']}] [{a['title'][:90]}]({a['url']})")
            if ev["joint"] > 0 and ev["lift"] < 2:
                st.warning("Co-mentioned no more often than two unrelated "
                           "popular terms would be.")
    else:
        st.caption("Click to query PubMed for this pair. Takes a few seconds.")

st.divider()
st.caption(
    "Hetionet v1.0 (2016 snapshot, 47,031 nodes, 2,250,197 edges). Labels from "
    "PharmacotherapyDB. 1,165 of 1,552 compounds carry no label in either "
    "direction, so for most candidates the system is extrapolating. "
    "Prior art: Rephetio (Himmelstein et al. 2017), TxGNN (Zitnik lab 2024).")
