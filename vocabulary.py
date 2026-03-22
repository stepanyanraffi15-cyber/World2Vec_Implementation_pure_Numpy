# WHY THIS FILE EXISTS: Transforms raw text into an integer-indexed, frequency-aware vocabulary.
# MATHEMATICAL OBJECT IT COMPUTES: Bijection word <-> index, plus relative frequency vector
#   f ∈ R^V where f_i = count_i / Σ counts.
# KEY DESIGN DECISION: idx2word is a list (not dict) since indices are contiguous 0..V-1;
#   words sorted by descending frequency for conventional ordering.
# NUMERICAL RISK: Relative frequencies can underflow for extremely rare words, but
#   min_count filtering eliminates them before that matters.

from __future__ import annotations

import re
from collections import Counter
from typing import Optional

import numpy as np


class Vocabulary:

    def __init__(self) -> None:
        self.word2idx: dict[str, int] = {}
        self.idx2word: list[str] = []
        self.freqs: np.ndarray = np.empty(0, dtype=np.float64)
        self._counts: np.ndarray = np.empty(0, dtype=np.int64)

    @property
    def size(self) -> int:
        return len(self.idx2word)

    def build(self, text: str, *, min_count: int = 5) -> "Vocabulary":
        if not text or not text.strip():
            raise ValueError("corpus text is empty")
        # FIX #8: use regex instead of .split()
        # .split() treats "hello," and "hello" as different types and keeps
        # punctuation attached.  re.findall('[a-z]+') extracts only alphabetic
        # sequences — correct on any English text, not just pre-cleaned corpora.
        tokens = re.findall(r'[a-z]+', text.lower())
        raw_counts = Counter(tokens)

        filtered = {w: c for w, c in raw_counts.items() if c >= min_count}
        if not filtered:
            raise ValueError(f"No words survive min_count={min_count}")

        sorted_words = sorted(filtered.keys(), key=lambda w: filtered[w], reverse=True)

        self.word2idx = {w: i for i, w in enumerate(sorted_words)}
        self.idx2word = sorted_words

        counts = np.array([filtered[w] for w in sorted_words], dtype=np.int64)
        self._counts = counts
        self.freqs = counts.astype(np.float64) / counts.sum()         # (V,)

        return self

    def token_ids(self, text: str) -> np.ndarray:
        # Same regex as build() — consistency is critical.  Using .split() here
        # while build() uses regex would produce OOV tokens that silently vanish.
        tokens = re.findall(r'[a-z]+', text.lower())
        return np.array(
            [self.word2idx[t] for t in tokens if t in self.word2idx],
            dtype=np.int32,
        )

    def lookup(self, word: str) -> Optional[int]:
        return self.word2idx.get(word)

    def word(self, idx: int) -> str:
        if idx < 0 or idx >= self.size:
            raise IndexError(f"Index {idx} out of vocabulary range [0, {self.size})")
        return self.idx2word[idx]
