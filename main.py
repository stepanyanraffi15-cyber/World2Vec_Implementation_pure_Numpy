#!/usr/bin/env python3
# WHY THIS FILE EXISTS: Single entry point — wires the full pipeline and runs evaluation.
# MATHEMATICAL OBJECT IT COMPUTES: None directly; orchestrates the modules that do.
# KEY DESIGN DECISION: All hyperparameters exposed via argparse with paper-standard
#   defaults; no hidden config file.
# NUMERICAL RISK: None beyond the modules it calls.

from __future__ import annotations

import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation import analogy, analogy_mul, nearest_neighbours, _normalise_rows
from trainer import Trainer, TrainerConfig
from visualise import plot_pca_query_neighbors, plot_pca_relations


SEED_WORDS = [
    "king", "queen", "man", "woman", "computer",
    "france", "university", "science", "war", "music",
]

ANALOGY_TESTS = [
    ("king", "man", "woman"),
    ("france", "paris", "london"),
    ("big", "bigger", "small"),
]

PCA_QUERY_WORDS = [
    "king", "queen", "france", "paris",
    "germany", "berlin", "man", "woman",
]

RELATION_PAIRS = [
    ("king",    "queen"),
    ("man",     "woman"),
    ("france",  "paris"),
    ("germany", "berlin"),
    ("big",     "bigger"),
    ("small",   "smaller"),
]

ANALOGY_GROUPS = [
    ("king",   "queen",   "man",     "woman"),
    ("france", "paris",   "germany", "berlin"),
    ("big",    "bigger",  "small",   "smaller"),
]


def load_text(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def _save_loss_curve(
    loss_history: list[tuple[int, float]],
    path: str,
) -> None:
    if not loss_history:
        return
    steps  = [s for s, _ in loss_history]
    losses = [l for _, l in loss_history]
    random_baseline = 7.62

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(steps, losses, linewidth=1.4, color="#2563eb", label="EMA loss")
    ax.axhline(
        y=random_baseline,
        color="#dc2626",
        linewidth=0.9,
        linestyle="--",
        label=f"random baseline ({random_baseline})",
    )
    ax.set_xlabel("training examples", fontsize=11)
    ax.set_ylabel("EMA loss", fontsize=11)
    ax.set_title("SGNS training — text8, 3 epochs, SGD + linear LR decay",
                 fontsize=12)
    ax.legend(fontsize=10)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Loss curve saved → {path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Skip-Gram Word2Vec with Negative Sampling — pure NumPy"
    )
    parser.add_argument("corpus", help="Path to plain-text corpus file (e.g. text8)")
    parser.add_argument("--embedding-dim",        type=int,   default=100)
    parser.add_argument("--window-size",          type=int,   default=5)
    parser.add_argument("--num-negatives",        type=int,   default=10)
    parser.add_argument("--learning-rate",        type=float, default=0.025)
    parser.add_argument("--min-count",            type=int,   default=5)
    parser.add_argument("--subsample-threshold",  type=float, default=1e-5)
    parser.add_argument("--epochs",               type=int,   default=3)
    parser.add_argument("--batch-size",           type=int,   default=256)
    parser.add_argument("--neg-table-size",       type=int,   default=100_000_000)
    parser.add_argument("--output",               type=str,   default="embeddings.npy")
    parser.add_argument("--checkpoint-prefix",    type=str,   default="checkpoint")
    parser.add_argument("--seed",                 type=int,   default=42)
    parser.add_argument(
        "--adagrad",
        action="store_true",
        help="Use AdaGrad optimiser (slower, worse on text8; see README)",
    )
    args = parser.parse_args()

    np.random.seed(args.seed)

    print(f"Loading corpus from {args.corpus}...")
    text = load_text(args.corpus)
    print(f"Corpus size: {len(text):,} characters")

    config = TrainerConfig(
        embedding_dim       = args.embedding_dim,
        window_size         = args.window_size,
        num_negatives       = args.num_negatives,
        learning_rate       = args.learning_rate,
        min_count           = args.min_count,
        subsample_threshold = args.subsample_threshold,
        epochs              = args.epochs,
        neg_table_size      = args.neg_table_size,
        batch_size          = args.batch_size,
        checkpoint_prefix   = args.checkpoint_prefix,
        use_adagrad         = args.adagrad,
    )

    trainer = Trainer(config)
    t0 = time.time()

    # FIX #6: train() now returns (model, vocab) — no hidden side-effect on trainer.
    model, vocab, loss_history = trainer.train(text)

    train_time = time.time() - t0

    print("\n" + "=" * 60)
    print("NEAREST NEIGHBOURS")
    print("=" * 60)
    W_norm = _normalise_rows(model.W)  # (V, d) — computed once for all seed words
    for word in SEED_WORDS:
        if vocab.lookup(word) is None:
            print(f"  '{word}' not in vocabulary, skipping")
            continue
        neighbours = nearest_neighbours(word, vocab, model, top_n=10, W_norm=W_norm)
        neighbour_str = ", ".join(f"{w} ({s:.3f})" for w, s in neighbours)
        print(f"  {word:>12s} → {neighbour_str}")

    print("\n" + "=" * 60)
    print("ANALOGIES  (a : b :: c : ?)")
    print("=" * 60)
    for a, b, c in ANALOGY_TESTS:
        print(f"  {a} : {b} :: {c} : ?")
        try:
            add_results = analogy(a, b, c, vocab, model, top_n=5)
            add_str = ", ".join(f"{w} ({s:.3f})" for w, s in add_results)
            print(f"    3CosAdd: {add_str}")
        except KeyError as e:
            print(f"    3CosAdd: SKIPPED ({e})")
        try:
            mul_results = analogy_mul(a, b, c, vocab, model, top_n=5)
            mul_str = ", ".join(f"{w} ({s:.3f})" for w, s in mul_results)
            print(f"    3CosMul: {mul_str}")
        except KeyError as e:
            print(f"    3CosMul: SKIPPED ({e})")

    np.save(args.output, model.W)
    print(f"\nEmbeddings saved → {args.output}")

    pca_neighbors_path = os.path.join("artifacts", "pca_neighbors.png")
    plot_pca_query_neighbors(
        model, vocab,
        output_path=pca_neighbors_path,
        query_words=PCA_QUERY_WORDS,
        top_k=8,
        mode="queries_and_neighbors",
    )

    pca_relations_path = os.path.join("artifacts", "pca_relations.png")
    plot_pca_relations(
        model, vocab,
        output_path=pca_relations_path,
        relation_pairs=RELATION_PAIRS,
        analogy_groups=ANALOGY_GROUPS,
    )

    loss_curve_path = os.path.join("artifacts", "loss_curve.png")
    _save_loss_curve(loss_history, loss_curve_path)

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Vocabulary size : {vocab.size:,}")
    print(f"  Embedding dim   : {args.embedding_dim}")
    print(f"  Batch size      : {args.batch_size}")
    print(f"  Training time   : {train_time:.1f}s")
    print(f"  Output file     : {os.path.abspath(args.output)}")
    print(f"  PCA neighbors   : {os.path.abspath(pca_neighbors_path)}")
    print(f"  PCA relations   : {os.path.abspath(pca_relations_path)}")
    print(f"  Loss curve      : {os.path.abspath(loss_curve_path)}")
    print(f"  Optimiser       : {'AdaGrad' if config.use_adagrad else 'SGD + linear decay'}")


if __name__ == "__main__":
    main()
