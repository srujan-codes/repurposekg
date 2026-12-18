# RepurposeKG

**Live demo: https://repurposekg-akyrsib9k6iybmpeiebl37.streamlit.app/**

Drug repurposing over the [Hetionet](https://het.io) biomedical knowledge
graph, built to answer one question: **how much of a link prediction model's
apparent ability to find repurposing candidates is real signal, and how much
is an artifact of which drugs and diseases happen to be well studied?**

The short answer, measured on a held-out test set: a degree-weighted path
count reaches 0.946 AUC against a degree-only baseline's 0.797, but an
ablation shows most of that gain comes from paths routing through *known
treatment edges* rather than through biology. The system is closer to a
nearest-neighbour recommender over existing indications than to a mechanistic
model, and it reports that about itself.

This is not a discovery tool. No result here is a claim about biology.

## Results

Test set: 114 compound-disease pairs across 44 diseases, held out from a
755-edge label set. Candidates are all 1,532 compounds in the graph, filtered
so that other known treatments for the same disease do not push the true
answer down the ranking.

| scorer | AUC | 95% CI | MRR | hit@10 | hit@50 |
|---|---|---|---|---|---|
| random (50 seeds) | 0.5045 | [0.4515, 0.5450] | 0.004 | 0.018 | 0.035 |
| ComplEx (see caveat) | ~0.52 | n/a | 0.012 | 0.013 | 0.046 |
| degree only | 0.7965 | [0.7480, 0.8448] | 0.037 | 0.044 | 0.219 |
| **DWPC, damping 0.4** | **0.9459** | **[0.9247, 0.9675]** | **0.179** | **0.430** | **0.614** |

Paired bootstrap, DWPC against the degree baseline on the same 114 pairs:
AUC difference +0.149, 95% CI [+0.117, +0.184], better on 93 pairs and worse
on 21, sign test p = 5.3e-12.

### The ablation is the actual finding

DWPC uses eight metapaths. Three route through `CtD` (treats) edges:
"a chemically similar compound treats this disease", "this compound treats a
similar disease", "a compound with similar side effects treats this disease".
Held-out labels are removed from the graph first, so these are not leakage.
They are, however, label adjacency rather than mechanism.

Validation set, damping 0.4:

| metapaths used | AUC | MRR | hit@50 |
|---|---|---|---|
| all 8 | 0.8909 | 0.154 | 0.513 |
| 5 biology only (no CtD-routing) | 0.7459 | 0.030 | 0.204 |
| 3 CtD-routing only | 0.8659 | 0.143 | 0.558 |

Biology-only is statistically indistinguishable from the degree baseline
(0.746 against 0.740). Strip out the paths that go through known treatments,
and five metapaths of genuine biological structure buy nothing over counting
how well connected a drug is.

### Why that is a coverage result, not an accuracy result

Biology-only scores **exactly zero for 1,079 of 1,552 compounds** and for
**28 of 113 true treatments**. It has no opinion about 70% of the candidate
pool. The full eight-metapath scorer cuts unscored compounds to 458 and
unscored treatments to 4.

So the honest statement is not "mechanistic paths perform as well as degree".
It is "mechanistic paths cover 30% of candidates and abstain on the rest, and
the aggregate metric is dominated by that abstention."

### What this looks like for one prediction

Top candidates for breast cancer, with the share of each score coming from
CtD-routing metapaths:

| compound | score | top metapath | CtD share | held-out positive |
|---|---|---|---|---|
| Gemcitabine | 0.368 | CdGuD | 22% | |
| Docetaxel | 0.333 | CrCtD | 76% | |
| Gefitinib | 0.324 | CrCtD | 65% | |
| Fulvestrant | 0.285 | CdGuD | 10% | yes |
| Doxorubicin | 0.282 | CcSEcC_tD | 41% | yes |
| Cabazitaxel | 0.279 | CrCtD | 94% | |

Docetaxel is ranked second via paclitaxel; both are taxanes. Gefitinib is
ranked third via lapatinib; both target the EGFR family. These are correct
and uninformative: the system is reporting chemical lookalikes of drugs that
already treat the disease.

Fulvestrant is the interesting case. It is a genuine held-out breast cancer
treatment, recovered at rank 6, with only 10% of its score from CtD-routing.
Mechanistic paths do find real treatments. They just do not dominate the
aggregate.

## Evaluation design

The modelling here is simple. The evaluation is where the work went.

**Three-way split.** 528 train / 113 validation / 114 test, fixed seed.
Damping, metapath set, and scorer choice were all selected on validation.
Test was evaluated once, at the end.

**Filtered ranking.** When scoring a held-out pair, other known treatments
for the same disease are removed from the candidate list, so a correct
prediction is not penalised by other correct answers.

**Midpoint tie handling.** The degree baseline produces large ties (mean 3.6
compounds at the same score). Optimistic tie handling would flatter it.

**AUC as the primary metric.** At n=114, MRR and hit@10 are low powered: they
only see the top of the ranking, where little happens at these performance
levels. In the degree-vs-random comparison MRR said "indistinguishable"
(CI [-0.0003, +0.0387]) while AUC said +0.248 with p = 1.7e-06. Both were
computed; AUC was chosen as the selection metric and MRR is reported
alongside. Note that MRR would have selected damping 0.2 instead of 0.4.

**Paired comparisons, not overlapping intervals.** Two scorers evaluated on
the same pairs give a paired sample. Comparing marginal confidence intervals
and checking for overlap is a weaker test, and here it would have given the
wrong answer at least once.

### An anomaly worth recording

The random baseline initially scored AUC 0.4466 on test with a bootstrap
interval of [0.3976, 0.4969] that excluded 0.5. A random scorer cannot be
reliably worse than chance, so something was wrong.

First hypothesis: the pair-level bootstrap ignores clustering, since 114
pairs sit in 44 diseases and pairs within a disease share one score vector.
A cluster bootstrap resampling diseases was implemented. The interval barely
moved. Hypothesis wrong.

Second hypothesis: both bootstraps resample pairs while holding the random
scores fixed at one seed, so neither can see seed variance. Running the
random scorer across 50 seeds gave mean AUC 0.5045, sd 0.0266, and placed
seed 42 in the bottom 4% of draws.

The harness was correct. One unlucky seed had been reported as if it were the
random floor. The baseline is now reported as a mean over seeds, and the
across-seed sd of 0.027 is larger than the pair bootstrap suggested, which
means seed choice dominates uncertainty for stochastic baselines here.

## Caveats

**The ComplEx row is approximate.** It was measured on an earlier 80/20
split, before the validation set existed, so it is not strictly comparable to
the other rows. Its median rank of 744 of 1,538 implies an AUC near 0.52.

**Only one ComplEx configuration was ever trained.** A hyperparameter sweep
was designed and written (`src/sweep.py`) but not run, for lack of compute.
So the claim is "a default-configuration ComplEx trained to convergence
performs at chance on this task", not "KGE models cannot do this task". The
diagnosis: `CtD` is 604 of 2,250,046 training triples, or 0.027% of the
signal. Training loss fell from 8.29 to 0.75 and flattened, and the model
scored at chance on its *own training labels*, so it converged without ever
learning the target relation.

**Hetionet is a 2016 snapshot.** Nothing approved since is in it. A
time-based evaluation against post-2016 approvals would be the right test of
real retrodiction and was not run.

**60 of 137 diseases have no treatment labels at all** and are out of scope.
Those are the zero-shot cases TxGNN was built for.

**Labels come from PharmacotherapyDB**, covering 97 diseases and 601 drugs.
Roughly 1,165 of 1,552 compounds carry no label in either direction, so for
most of the candidate pool the model is extrapolating, not recalling.

## Prior art

This project does not compete with either of these and reimplements ideas
from both.

- **Project Rephetio** (Himmelstein et al., *eLife* 2017) built Hetionet and
  introduced degree-weighted path counts. The DWPC implementation here is a
  simplified version, and damping 0.4 reproduces their choice.
- **TxGNN** (Zitnik lab, *Nature Medicine* 2024) is a graph foundation model
  for zero-shot drug repurposing covering 17,080 diseases, including those
  with no existing treatments. It also ships a path-based explainer.

## Running it

```bash
conda create -n repurposekg python=3.11 -y
conda activate repurposekg
pip install pandas numpy scipy matplotlib

mkdir -p data && cd data
curl -L -o nodes.tsv \
  https://raw.githubusercontent.com/hetio/hetionet/master/hetnet/tsv/hetionet-v1.0-nodes.tsv
curl -L -o edges.sif.gz \
  https://media.githubusercontent.com/media/hetio/hetionet/master/hetnet/tsv/hetionet-v1.0-edges.sif.gz
cd ..

python src/load_hetionet.py
python src/split.py
python src/evaluate.py
python src/pathcount.py
python src/ablate.py
python src/explain.py
python src/compare.py reports/perpair/degree_valid.csv \
                      reports/perpair/dwpc_d0.4_valid.csv
```

The edges file is stored with Git LFS, so the raw.githubusercontent URL
returns a 133-byte pointer. The media.githubusercontent URL returns the real
12 MB file.

| file | what it does |
|---|---|
| `load_hetionet.py` | loads the graph, checks referential integrity, reports degree |
| `split.py` | fixed three-way split over the 755 CtD edges |
| `evaluate.py` | shared ranking metrics, filtered ranking, bootstrap CIs, baselines |
| `compare.py` | paired bootstrap and sign test between two scorers |
| `pathcount.py` | degree-weighted path counts over eight metapaths |
| `ablate.py` | CtD-routing vs biology-only metapath ablation |
| `cluster_boot.py` | cluster bootstrap resampling diseases rather than pairs |
| `explain.py` | per-metapath score breakdown and intermediate node extraction |
| `sweep.py` | hyperparameter sweep harness (written, not run) |
| `train_model.py` | ComplEx training, superseded by DWPC |

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py   # Hetionet edges and nodes into data/
python src/split.py           # fixed seed (42), same split every run
export NCBI_EMAIL="you@example.com"   # optional, contact for PubMed requests
streamlit run app.py
```

`data/` and the trained model weights are not in the repo. The scripts above create what the app needs.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py   # Hetionet edges and nodes into data/
python src/split.py           # fixed seed (42), same split every run
export NCBI_EMAIL="you@example.com"   # optional, contact for PubMed requests
streamlit run app.py
```

`data/` and the trained model weights are not in the repo. The scripts above create what the app needs.
