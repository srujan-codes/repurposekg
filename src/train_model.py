"""Day 3: train a KGE model on Hetionet and score it with the day 2 metrics.

The model is trained by PyKEEN but evaluated by evaluate_ranking, the same
function the degree and random baselines used. PyKEEN's own metrics use
different filtering and tie conventions, so mixing them would silently
invalidate the comparison.

This revision adds two diagnostics and changes no hyperparameters:
  1. the loss trajectory, to see whether training had converged
  2. ranking performance on TRAINING labels, to separate underfitting
     (bad on both) from memorisation (good on train, bad on test)
"""
import numpy as np
import pandas as pd
import torch
from pykeen.models import ComplEx
from pykeen.training import SLCWATrainingLoop
from pykeen.triples import TriplesFactory
from torch.optim import Adam

from evaluate import (REPORTS, evaluate_ranking, known_positives, load_graph,
                      load_split, summarise)

EMBEDDING_DIM = 128
NUM_EPOCHS = 20
BATCH_SIZE = 8192
SEED = 42


def build_training_triples(edges: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Every edge except the held-out test CtD edges."""
    test_pairs = set(zip(test.source, test.target))
    ctd = edges[edges.metaedge == "CtD"]
    held_out_idx = [i for i, (s, t) in zip(ctd.index, zip(ctd.source, ctd.target))
                    if (s, t) in test_pairs]

    train_edges = edges.drop(index=held_out_idx)
    print(f"total edges:      {len(edges):,}")
    print(f"held out:         {len(held_out_idx)}")
    print(f"training edges:   {len(train_edges):,}")

    remaining = train_edges[train_edges.metaedge == "CtD"]
    overlap = test_pairs & set(zip(remaining.source, remaining.target))
    assert not overlap, f"LEAKAGE: {len(overlap)} test pairs still in training"
    print(f"leakage check:    passed, 0 of {len(test_pairs)} test pairs in training")

    share = len(remaining) / len(train_edges)
    print(f"CtD share of training signal: {len(remaining)} edges = {share:.4%}")

    return train_edges[["source", "metaedge", "target"]].to_numpy(dtype=str)


def make_model_scorer(model, factory: TriplesFactory, all_compounds: np.ndarray):
    """Score every compound for a given disease under the CtD relation.

    Compounds absent from the training graph score -inf so that the candidate
    set stays identical to the baselines rather than quietly shrinking.
    """
    e2i = factory.entity_to_id
    ctd_id = factory.relation_to_id["CtD"]
    device = next(model.parameters()).device

    scorable = [c for c in all_compounds if c in e2i]
    missing = len(all_compounds) - len(scorable)
    print(f"compounds scorable by model: {len(scorable)} ({missing} unseen -> -inf)")

    head_ids = torch.tensor([e2i[c] for c in scorable], dtype=torch.long, device=device)
    rel_ids = torch.full_like(head_ids, ctd_id)

    def score_fn(disease: str) -> pd.Series:
        out = pd.Series(-np.inf, index=all_compounds, dtype=float)
        if disease not in e2i:
            return out
        tail_ids = torch.full_like(head_ids, e2i[disease])
        batch = torch.stack([head_ids, rel_ids, tail_ids], dim=1)
        with torch.no_grad():
            scores = model.score_hrt(batch).squeeze(-1).detach().cpu().numpy()
        out.loc[scorable] = scores
        return out

    return score_fn


def report_losses(losses) -> None:
    if not losses:
        return
    losses = list(losses)
    print("\nloss trajectory:")
    marks = [0, len(losses) // 4, len(losses) // 2, 3 * len(losses) // 4, -1]
    for i in marks:
        print(f"  epoch {i % len(losses) + 1:>3}: {losses[i]:.4f}")
    drop = (losses[-5] - losses[-1]) / max(losses[-5], 1e-9) if len(losses) >= 5 else float("nan")
    print(f"  relative fall over last 5 epochs: {drop:.2%}")
    print("  (near zero means converged; still falling means undertrained)")


def main() -> None:
    nodes, edges = load_graph()
    train, test = load_split()
    positives = known_positives(train, test)

    triples = build_training_triples(edges, test)
    factory = TriplesFactory.from_labeled_triples(triples)
    print(f"entities: {factory.num_entities:,}   relations: {factory.num_relations}")

    torch.manual_seed(SEED)
    model = ComplEx(triples_factory=factory, embedding_dim=EMBEDDING_DIM,
                    random_seed=SEED)
    optimizer = Adam(params=model.get_grad_params())
    loop = SLCWATrainingLoop(model=model, triples_factory=factory,
                             optimizer=optimizer)

    print(f"\ntraining ComplEx dim={EMBEDDING_DIM} epochs={NUM_EPOCHS} "
          f"on {next(model.parameters()).device}")
    losses = loop.train(triples_factory=factory, num_epochs=NUM_EPOCHS,
                        batch_size=BATCH_SIZE)
    report_losses(losses)

    all_compounds = nodes.loc[nodes.kind == "Compound", "id"].to_numpy()
    score_fn = make_model_scorer(model, factory, all_compounds)

    REPORTS.mkdir(exist_ok=True)

    test_pairs = evaluate_ranking(score_fn, test, positives)
    test_pairs.to_csv(REPORTS / "model_complex_per_pair.csv", index=False)
    test_summary = summarise(test_pairs, "ComplEx on TEST labels")
    test_summary.to_csv(REPORTS / "model_complex_summary.csv")

    train_sample = train.sample(n=min(151, len(train)), random_state=SEED)
    train_scored = evaluate_ranking(score_fn, train_sample, positives)
    summarise(train_scored, "ComplEx on TRAIN labels (sample, same size)")

    print("\ndiagnosis guide:")
    print("  train MRR also near random  -> underfitting, CtD never learned")
    print("  train MRR high, test low    -> memorisation, no generalisation")

    torch.save(model.state_dict(), REPORTS / "complex_model.pt")
    print(f"\nwrote {REPORTS / 'model_complex_summary.csv'}")


if __name__ == "__main__":
    main()
