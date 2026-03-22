from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from dataset import generate_pairs
from sampling import NegativeSampler
from vocabulary import Vocabulary


def _tok(i: int) -> str:
    return f"{chr(ord('a') + i // 26)}{chr(ord('a') + i % 26)}"


def _vocab_and_sampler(
    text: str,
    *,
    table_size: int = 5000,
    threshold: float = 1e-5,
) -> tuple[Vocabulary, NegativeSampler]:
    vocab = Vocabulary().build(text, min_count=1)
    sampler = NegativeSampler(vocab, table_size=table_size, threshold=threshold)
    return vocab, sampler


def test_no_self_pairs() -> None:
    text = " ".join(_tok(i) for i in range(5))
    vocab, sampler = _vocab_and_sampler(text, threshold=1.0)
    token_ids = vocab.token_ids(text)
    assert np.array_equal(token_ids, np.arange(5, dtype=np.int32))
    for c, ctx in generate_pairs(token_ids, sampler, window_size=2):
        assert c != ctx


def test_context_within_window() -> None:
    text = " ".join(_tok(i) for i in range(100))
    vocab, sampler = _vocab_and_sampler(text, threshold=1.0)
    token_ids = vocab.token_ids(text)
    assert len(token_ids) == 100
    pos_by_id = {int(t): p for p, t in enumerate(token_ids)}
    for c, ctx in generate_pairs(token_ids, sampler, window_size=3):
        assert abs(pos_by_id[c] - pos_by_id[ctx]) <= 3


def test_dynamic_window_range() -> None:
    text = " ".join(_tok(i) for i in range(20))
    vocab, _ = _vocab_and_sampler(text, table_size=8000, threshold=1.0)
    token_ids = vocab.token_ids(text)
    assert len(token_ids) == 20
    pos_by_id = {int(t): p for p, t in enumerate(token_ids)}
    distances: set[int] = set()
    for seed in range(1000):
        np.random.seed(seed)
        sampler = NegativeSampler(vocab, table_size=8000, threshold=1.0)
        for c, ctx in generate_pairs(token_ids, sampler, window_size=5):
            distances.add(abs(pos_by_id[c] - pos_by_id[ctx]))
    assert {1, 2, 3, 4, 5}.issubset(distances)
    assert 6 not in distances


def test_subsampling_reduces_corpus() -> None:
    build_text = ("a " * 900) + ("b " * 100)
    vocab, sampler = _vocab_and_sampler(build_text, table_size=4000, threshold=1e-5)
    stream = " ".join(["a"] * 1000)
    token_ids = vocab.token_ids(stream)
    assert len(token_ids) == 1000
    window_size = 5
    max_unsubsampled = 1000 * 2 * window_size
    pairs = list(generate_pairs(token_ids, sampler, window_size=window_size))
    assert len(pairs) < 0.5 * max_unsubsampled


def test_returns_pairs_not_triples() -> None:
    text = " ".join(_tok(i) for i in range(4))
    vocab, sampler = _vocab_and_sampler(text, threshold=1.0)
    token_ids = vocab.token_ids(text)
    gen = generate_pairs(token_ids, sampler, window_size=2)
    first = next(gen)
    assert len(first) == 2
    assert isinstance(first[0], int)
    assert isinstance(first[1], int)


if __name__ == "__main__":
    tests = [
        test_no_self_pairs,
        test_context_within_window,
        test_dynamic_window_range,
        test_subsampling_reduces_corpus,
        test_returns_pairs_not_triples,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {test.__name__}\n        {e}")
        except Exception as e:
            print(f"  FAIL  {test.__name__}\n        {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
    if passed < len(tests):
        sys.exit(1)
