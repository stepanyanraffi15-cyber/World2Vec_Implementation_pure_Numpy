from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from sampling import NegativeSampler, compute_keep_probs
from vocabulary import Vocabulary


def _tok(i: int) -> str:
    return f"{chr(ord('a') + i // 26)}{chr(ord('a') + i % 26)}"


def test_keep_probs_rare_words_are_1() -> None:
    v = 200_000
    freqs = np.full(v, 1.0 / v, dtype=np.float64)
    keep = compute_keep_probs(freqs, threshold=1e-5)
    assert np.allclose(keep, 1.0)


def test_keep_probs_frequent_word_is_low() -> None:
    freqs = np.array([0.07, 0.93], dtype=np.float64)
    keep = compute_keep_probs(freqs, threshold=1e-5)
    assert abs(float(keep[0]) - 0.012) < 1e-3


def test_table_contains_every_word() -> None:
    text = " ".join(_tok(i) for i in range(20))
    vocab = Vocabulary().build(text, min_count=1)
    sampler = NegativeSampler(vocab, table_size=5000, threshold=1e-5)
    present = set(np.unique(sampler.table).tolist())
    assert present == set(range(20))


def test_sample_negatives_excludes_center() -> None:
    text = " ".join(_tok(i) for i in range(20))
    vocab = Vocabulary().build(text, min_count=1)
    sampler = NegativeSampler(vocab, table_size=5000, threshold=1e-5)
    for center in range(20):
        neg = sampler.sample_negatives(center, k=10)
        assert center not in set(neg.tolist())


def test_sample_negatives_batch_shape() -> None:
    text = " ".join(_tok(i) for i in range(20))
    vocab = Vocabulary().build(text, min_count=1)
    sampler = NegativeSampler(vocab, table_size=5000, threshold=1e-5)
    center_batch = np.arange(32, dtype=np.int32) % 20
    out = sampler.sample_negatives_batch(center_batch, k=5)
    assert out.shape == (32, 5)


def test_sample_negatives_batch_no_center_in_results() -> None:
    text = " ".join(_tok(i) for i in range(20))
    vocab = Vocabulary().build(text, min_count=1)
    sampler = NegativeSampler(vocab, table_size=5000, threshold=1e-5)
    center_batch = np.arange(32, dtype=np.int32) % 20
    result = sampler.sample_negatives_batch(center_batch, k=5)
    for b in range(32):
        assert int(center_batch[b]) not in set(result[b].tolist())


if __name__ == "__main__":
    tests = [
        test_keep_probs_rare_words_are_1,
        test_keep_probs_frequent_word_is_low,
        test_table_contains_every_word,
        test_sample_negatives_excludes_center,
        test_sample_negatives_batch_shape,
        test_sample_negatives_batch_no_center_in_results,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            print(f"  PASS  {test.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"  FAIL  {test.__name__}\n        {e}")
    print(f"\n{passed}/{len(tests)} tests passed")
    if passed < len(tests):
        sys.exit(1)
