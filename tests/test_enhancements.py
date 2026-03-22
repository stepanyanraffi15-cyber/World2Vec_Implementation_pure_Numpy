from __future__ import annotations

import os
import sys
import tempfile

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from evaluation import analogy_mul, pca_2d
from gradients import BatchGradients
from model import SGNSModel
from optimiser import AdaGrad
from vocabulary import Vocabulary
from visualise import plot_embeddings_pca


def test_adagrad_duplicate_center_uses_add_at_accumulator() -> None:
    model = SGNSModel(vocab_size=2, embedding_dim=2)
    model.W.fill(1.0)
    model.W_.fill(1.0)
    opt = AdaGrad(model, eps=1e-8)
    lr = 0.1
    center_batch = np.array([0, 0], dtype=np.int32)
    context_batch = np.array([1, 1], dtype=np.int32)
    neg_batch = np.array([[1], [1]], dtype=np.int32)
    grad_centers = np.array([[1.0, 0.0], [0.0, 2.0]], dtype=np.float32)
    grad_contexts = np.zeros((2, 2, 2), dtype=np.float32)
    grads = BatchGradients(
        grad_centers=grad_centers, grad_contexts=grad_contexts
    )
    opt.step(center_batch, context_batch, neg_batch, grads, lr)
    h0 = np.array([1.0, 4.0], dtype=np.float64)
    eff = lr / (np.sqrt(h0) + 1e-8)
    expected_w0 = np.array([1.0, 1.0], dtype=np.float64) - eff * np.array(
        [1.0, 2.0], dtype=np.float64
    )
    assert np.allclose(model.W[0].astype(np.float64), expected_w0, rtol=1e-5)
    assert np.allclose(opt.H_W[0].astype(np.float64), h0, rtol=1e-5)


def test_analogy_mul_deterministic_ranking() -> None:
    text = "a a a b b b c c c d d d e e e"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=3)
    ia = vocab.lookup("a")
    ib = vocab.lookup("b")
    ic = vocab.lookup("c")
    id_ = vocab.lookup("d")
    ie = vocab.lookup("e")
    assert ia is not None and ib is not None and ic is not None
    assert id_ is not None and ie is not None
    model.W[ia] = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    model.W[ib] = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    model.W[ic] = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    model.W[id_] = np.array([0.0, 1.0, 1.0], dtype=np.float32)
    model.W[ie] = np.array([1.0, 1.0, 0.0], dtype=np.float32)
    out = analogy_mul("a", "b", "c", vocab, model, top_n=2, eps=1e-3)
    assert len(out) == 2
    assert out[0][0] == "d"
    assert out[1][0] == "e"


def test_analogy_mul_excludes_query_words() -> None:
    text = "a a a b b b c c c d d d e e e f f f"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=4)
    rng = np.random.default_rng(0)
    model.W = rng.standard_normal((vocab.size, 4), dtype=np.float64).astype(
        np.float32
    )
    out = analogy_mul("a", "b", "c", vocab, model, top_n=5)
    assert len(out) == min(5, vocab.size - 3)
    for w, _s in out:
        assert w not in ("a", "b", "c")


def test_analogy_mul_keyerror_missing_word() -> None:
    text = "a a a b b b"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=2)
    try:
        analogy_mul("a", "b", "missingxyz", vocab, model, top_n=3)
    except KeyError as e:
        assert "Words not in vocabulary" in str(e)
    else:
        raise AssertionError("expected KeyError")


def test_pca_2d_words_returns_two_columns() -> None:
    text = "a a a b b b c c c"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=3)
    model.W = np.arange(vocab.size * 3, dtype=np.float32).reshape(
        vocab.size, 3
    )
    coords, labels = pca_2d(model, vocab, words=["a", "b", "c"])
    assert coords.shape == (3, 2)
    assert labels == ["a", "b", "c"]


def test_plot_embeddings_pca_writes_png() -> None:
    text = "a a a b b b c c c d d d"
    vocab = Vocabulary().build(text, min_count=1)
    model = SGNSModel(vocab.size, embedding_dim=3)
    model.W = np.random.default_rng(1).standard_normal(
        (vocab.size, 3), dtype=np.float64
    ).astype(np.float32)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "out_pca.png")
        plot_embeddings_pca(
            model,
            vocab,
            output_path=path,
            seed_words=["a", "b"],
            comparison_pairs=[("a", "c"), ("missing", "x")],
        )
        assert os.path.isfile(path)
        assert os.path.getsize(path) > 0


def test_adagrad_eps_must_be_positive() -> None:
    model = SGNSModel(3, 2)
    try:
        AdaGrad(model, eps=0.0)
    except ValueError as e:
        assert "eps" in str(e).lower()
    else:
        raise AssertionError("expected ValueError")


if __name__ == "__main__":
    tests = [
        test_adagrad_duplicate_center_uses_add_at_accumulator,
        test_analogy_mul_deterministic_ranking,
        test_analogy_mul_excludes_query_words,
        test_analogy_mul_keyerror_missing_word,
        test_pca_2d_words_returns_two_columns,
        test_plot_embeddings_pca_writes_png,
        test_adagrad_eps_must_be_positive,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {test.__name__}\n        {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
    if passed < len(tests):
        sys.exit(1)
