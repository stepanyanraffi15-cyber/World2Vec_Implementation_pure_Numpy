from __future__ import annotations
import os, sys, tempfile
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
from evaluation import analogy_mul, pca_2d, pca_2d_with_explained_variance
from model import SGNSModel
from vocabulary import Vocabulary
from visualise import plot_pca_query_neighbors, plot_pca_relations


def test_pca_2d_with_explained_variance_sums_le_one() -> None:
    text = "a a a b b b c c c"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=3)
    model.W = np.arange(vocab.size * 3, dtype=np.float32).reshape(vocab.size, 3)
    coords, labels, ev = pca_2d_with_explained_variance(
        model, vocab, words=["a", "b", "c"]
    )
    assert coords.shape == (3, 2)
    assert labels == ["a", "b", "c"]
    assert len(ev) == 2
    assert 0.0 <= ev[0] <= 1.0 and 0.0 <= ev[1] <= 1.0
    assert ev[0] + ev[1] <= 1.0 + 1e-6


def test_plot_pca_query_neighbors_writes_png() -> None:
    text = "a a a b b b c c c d d d e e e"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=3)
    model.W = np.random.default_rng(2).standard_normal(
        (vocab.size, 3), dtype=np.float64).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "neighbors.png")
        plot_pca_query_neighbors(
            model, vocab, output_path=path,
            query_words=["a", "b", "missingxyz"], top_k=2,
        )
        assert os.path.isfile(path) and os.path.getsize(path) > 0


def test_plot_pca_query_neighbors_all_oov_no_file() -> None:
    text = "a a a b b b"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=2)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "none.png")
        plot_pca_query_neighbors(
            model, vocab, output_path=path,
            query_words=["zzz", "qqq"], top_k=1,
        )
        assert not os.path.isfile(path)


def test_plot_pca_relations_writes_png() -> None:
    text = " ".join(
        w + " " + w + " " + w for w in
        ["king","queen","man","woman","france","paris","germany","berlin",
         "big","bigger","small","smaller"]
    )
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=4)
    model.W = np.random.default_rng(42).standard_normal(
        (vocab.size, 4), dtype=np.float64).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "relations.png")
        plot_pca_relations(
            model, vocab, output_path=path,
            relation_pairs=[("king","queen"), ("man","woman"), ("france","paris")],
            analogy_groups=[("king","queen","man","woman")],
        )
        assert os.path.isfile(path) and os.path.getsize(path) > 0


def test_plot_pca_relations_all_oov_no_file() -> None:
    text = "a a a b b b"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=2)
    model.W.fill(0.1)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "should_not_exist.png")
        plot_pca_relations(
            model, vocab, output_path=path,
            relation_pairs=[("zzz","qqq")],
        )
        assert not os.path.isfile(path)


def test_plot_pca_relations_partial_oov_still_writes() -> None:
    """If some words are OOV but >= 3 are valid, the plot should still write."""
    text = "king king king queen queen queen man man man woman woman woman"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=3)
    model.W = np.random.default_rng(7).standard_normal(
        (vocab.size, 3), dtype=np.float64).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "partial.png")
        plot_pca_relations(
            model, vocab, output_path=path,
            relation_pairs=[("king","queen"), ("missingword","woman")],
        )
        assert os.path.isfile(path) and os.path.getsize(path) > 0


if __name__ == "__main__":
    tests = [
        test_pca_2d_with_explained_variance_sums_le_one,
        test_plot_pca_query_neighbors_writes_png,
        test_plot_pca_query_neighbors_all_oov_no_file,
        test_plot_pca_relations_writes_png,
        test_plot_pca_relations_all_oov_no_file,
        test_plot_pca_relations_partial_oov_still_writes,
    ]
    passed = 0
    for test in tests:
        try:
            test(); print(f"  PASS  {test.__name__}"); passed += 1
        except Exception as e:
            print(f"  FAIL  {test.__name__}\n        {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
    if passed < len(tests):
        sys.exit(1)
