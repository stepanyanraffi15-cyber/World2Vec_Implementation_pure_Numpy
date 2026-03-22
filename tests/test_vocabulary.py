# HOW TO RUN:
#   From project root:  python -m pytest tests/test_vocabulary.py -v
#   Or directly:        python tests/test_vocabulary.py

from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from vocabulary import Vocabulary


def test_min_count_filtering():
    text = "alpha alpha alpha beta beta gamma"
    vocab = Vocabulary().build(text, min_count=3)
    assert "alpha" in vocab.word2idx
    assert "beta" not in vocab.word2idx
    assert "gamma" not in vocab.word2idx


def test_frequency_ordering():
    text = "dog dog dog dog cat cat cat"
    vocab = Vocabulary().build(text, min_count=1)
    assert vocab.idx2word[0] == "dog"
    assert vocab.word2idx["dog"] == 0


def test_token_ids_drops_oov():
    text = "only known words here here here"
    vocab = Vocabulary().build(text, min_count=1)
    extended = "only known words here here here unknownxyz unknownxyz"
    ids = vocab.token_ids(extended)
    assert len(ids) == 6
    assert "unknownxyz" not in vocab.word2idx


def test_regex_strips_punctuation():
    text = "Hello, hello world world test test test"
    vocab = Vocabulary().build(text, min_count=2)
    assert "hello" in vocab.word2idx
    assert "world" in vocab.word2idx
    assert "test" in vocab.word2idx


def test_freqs_sum_to_one():
    text = "a a b b b c c c"
    vocab = Vocabulary().build(text, min_count=1)
    assert abs(float(vocab.freqs.sum()) - 1.0) < 1e-10


def test_empty_corpus_raises():
    for bad in ("", "   ", "\n\t"):
        try:
            Vocabulary().build(bad, min_count=1)
        except ValueError as e:
            assert "empty" in str(e).lower()
        else:
            raise AssertionError(f"expected ValueError for {bad!r}")


def test_bijection():
    text = "x x y y y z z z z"
    vocab = Vocabulary().build(text, min_count=1)
    for i in range(vocab.size):
        assert vocab.word2idx[vocab.idx2word[i]] == i
    for w in vocab.idx2word:
        assert vocab.idx2word[vocab.word2idx[w]] == w


if __name__ == "__main__":
    tests = [
        test_min_count_filtering,
        test_frequency_ordering,
        test_token_ids_drops_oov,
        test_regex_strips_punctuation,
        test_freqs_sum_to_one,
        test_empty_corpus_raises,
        test_bijection,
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
