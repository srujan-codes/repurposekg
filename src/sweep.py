"""Hyperparameter sweep over a PRE-DECLARED grid, scored on validation only.

This script has no code path that loads test.tsv as an evaluation target.
That is deliberate and must stay true. Tuning against test fits the test set
to your decisions and makes the final number meaningless.

The grid below is fixed before any results are seen. Do not expand it because
nothing beat the baseline: that is the same test-fitting error one level up.
If the grid is exhausted and the model still loses, that is the result.

Resumable: already-completed configs are skipped, so the sweep can be stopped
and restarted. Every run is logged, including bad ones, because a table of
what failed is more informative to a reader than the winner alone.
"""
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pykeen.models import ComplEx, RotatE
from pykeen.training import SLCWATrainingLoop
from pykeen.triples import TriplesFactory
from torch.optim import Adam

from evaluate import (PERPAIR, REPORTS, all_known_positives, evaluate_ranking,
                      load_graph, load_split, summarise)

SEED = 42
EMBEDDING_DIM = 256
NUM_EPOCHS = 40
BATCH_SIZE = 8192

MODELS = {"ComplEx": ComplEx, "RotatE": RotatE}

GRID = {
    "model": ["ComplEx", "RotatE"],
    "ctd_oversample": [1, 50, 200],
    "num_negs_per_pos": [1, 32],
}

LOG = REPORTS / "sweep_log.csv"


def build_triples(edges: pd.DataFrame, test_pairs: set, valid_pairs: set,
                  ctd_oversample: int) -> np.ndarray:
    """All edges except held-out CtD, with training CtD optionally repeated.

    Oversampling tests the hypothesis from day 3: CtD is 0.027% of the
    training signal, so the optimiser converges on the bulk relations and
    never learns the target relation.
    """
    held = test_pairs | valid_pairs
    ctd = edges[edges.metaedge == "CtD"]
    is_held = [(s, t) in held for s, t in zip(ctd.source, ctd.target)]
    drop_idx = ctd.index[is_held]

    kept = edges.drop(index=drop_idx)
    train_ctd = kept[kept.metaedge == "CtD"]
    assert not (held & set(zip(train_ctd.source, train_ctd.target))), "LEAKAGE"

    cols = ["source", "metaedge", "target"]
    base = kept[cols]
    if ctd_oversample > 1:
        extra = pd.concat([train_ctd[cols]] * (ctd_oversample - 1))
        base = pd.concat([base, extra])
    return base.to_numpy(dtype=str)


def make_scorer(model, factory: TriplesFactory, all_compounds: np.ndarray):
    e2i = factory.entity_to_id
    ctd_id = factory.relation_to_id["CtD"]
    device = next(model.parameters()).device
    scorable = [c for c in all_compounds if c in e2i]
    head_ids = torch.tensor([e2i[c] for c in scorable], dtype=torch.long, device=device)
    rel_ids = torch.full_like(head_ids, ctd_id)

    def score_fn(disease: str) -> pd.Series:
        out = pd.Series(-np.inf, index=all_compounds, dtype=float)
        if disease not in e2i:
            return out
        tail_ids = torch.full_like(head_ids, e2i[disease])
        batch = torch.stack([head_ids, rel_ids, tail_ids], dim=1)
        with torch.no_grad():
            out.loc[scorable] = model.score_hrt(batch).squeeze(-1).cpu().numpy()
        return out

    return score_fn


def run_one(config: dict, edges, nodes, valid, positives,
            test_pairs, valid_pairs) -> dict:
    triples = build_triples(edges, test_pairs, valid_pairs,
                            config["ctd_oversample"])
    factory = TriplesFactory.from_labeled_triples(triples)

    if factory.num_triples < len(triples):
        print(f"  WARNING: factory kept {factory.num_triples:,} of "
              f"{len(triples):,} triples. Duplicates were collapsed, so "
              f"oversampling had no effect. Stop and report this.")

    torch.manual_seed(SEED)
    model = MODELS[config["model"]](triples_factory=factory,
                                    embedding_dim=EMBEDDING_DIM,
                                    random_seed=SEED).to("cuda" if torch.cuda.is_available() else "cpu")
    loop = SLCWATrainingLoop(
        model=model,
        triples_factory=factory,
        optimizer=Adam(params=model.get_grad_params()),
        negative_sampler="basic",
        negative_sampler_kwargs=dict(
            num_negs_per_pos=config["num_negs_per_pos"]),
    )

    start = time.time()
    losses = loop.train(triples_factory=factory, num_epochs=NUM_EPOCHS,
                        batch_size=BATCH_SIZE, use_tqdm=False)
    minutes = (time.time() - start) / 60

    all_compounds = nodes.loc[nodes.kind == "Compound", "id"].to_numpy()
    per_pair = evaluate_ranking(make_scorer(model, factory, all_compounds),
                                valid, positives)

    PERPAIR.mkdir(parents=True, exist_ok=True)
    slug = (f"{config['model']}_os{config['ctd_oversample']}"
            f"_neg{config['num_negs_per_pos']}_valid")
    per_pair.to_csv(PERPAIR / f"{slug}.csv", index=False)

    result = summarise(per_pair, f"{config} on VALID", quiet=True)
    result["perpair_file"] = f"{slug}.csv"

    result.update(config)
    result["n_training_triples"] = int(factory.num_triples)
    result["final_loss"] = float(losses[-1]) if losses else float("nan")
    result["loss_fall_last_5"] = (
        float((losses[-5] - losses[-1]) / max(losses[-5], 1e-9))
        if losses and len(losses) >= 5 else float("nan"))
    result["minutes"] = round(minutes, 1)
    return result


def main() -> None:
    nodes, edges = load_graph()
    valid = load_split("valid")
    positives = all_known_positives()

    # Pair sets only, used to exclude edges from training. No scoring on them.
    test_pairs = set(zip(*load_split("test")[["source", "target"]].values.T))
    valid_pairs = set(zip(valid.source, valid.target))

    keys = list(GRID)
    configs = [dict(zip(keys, combo)) for combo in itertools.product(*GRID.values())]

    REPORTS.mkdir(exist_ok=True)
    done = set()
    if LOG.exists():
        prior = pd.read_csv(LOG)
        done = {json.dumps({k: r[k] for k in keys}, sort_keys=True)
                for _, r in prior.iterrows()}

    print(f"{len(configs)} configs, {len(done)} already done\n")

    for i, config in enumerate(configs, 1):
        key = json.dumps(config, sort_keys=True)
        if key in done:
            print(f"[{i}/{len(configs)}] skip (done): {config}")
            continue
        print(f"[{i}/{len(configs)}] {config}")
        result = run_one(config, edges, nodes, valid, positives,
                         test_pairs, valid_pairs)
        print(f"  valid MRR {result['MRR_micro']:.4f} "
              f"[{result['MRR_micro_lo']:.4f}, {result['MRR_micro_hi']:.4f}]   "
              f"hit@10 {result['hit@10_micro']:.4f}   "
              f"{result['minutes']} min")

        row = pd.DataFrame([result])
        row.to_csv(LOG, mode="a", header=not LOG.exists(), index=False)

    print(f"\nsweep complete. log: {LOG}")


if __name__ == "__main__":
    main()
