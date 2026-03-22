# WHY THIS FILE EXISTS: Implements the two sampling mechanisms from Mikolov et al. 2013 —
#   subsampling of frequent words and noise distribution for negative sampling.
# MATHEMATICAL OBJECT IT COMPUTES:
#   (A) Per-word keep probability: P(keep w) = min(1, sqrt(t/f(w)) + t/f(w))
#   (B) Unigram noise table: a large array where word i appears proportional to
#       f(i)^(3/4), enabling O(1) negative draws.
# KEY DESIGN DECISION: Precomputed lookup table of size 1e8 for negatives instead of
#   np.random.choice — O(1) per sample vs O(V log V).
# NUMERICAL RISK: f(w)^0.75 for very small f(w) is fine (just gets smaller), but the
#   table discretisation can round rare words to 0 entries; floor-of-1 guard handles this.

from __future__ import annotations

import numpy as np

from vocabulary import Vocabulary


# ---------------------------------------------------------------------------
# Subsampling of frequent words
# ---------------------------------------------------------------------------
#
# From Mikolov 2013, the probability of *keeping* word w during training is:
#
#   P(keep w) = min(1,  sqrt(t / f(w))  +  t / f(w) )
#
# where f(w) is the relative frequency and t is a threshold (typically 1e-5).
#
# Two-term anatomy:
#   sqrt(t/f) — dominant for very frequent words (f >> t).  For "the" with
#               f ≈ 0.07, sqrt(1e-5 / 0.07) ≈ 0.012.  Aggressive downsampling.
#   t/f       — dominant for moderate-frequency words.  For a word with
#               f = 1e-4, t/f = 0.1, sqrt(t/f) ≈ 0.316, sum ≈ 0.42.
#   For f < t both terms > 1 so min clips to 1 — rare words always kept.
# ---------------------------------------------------------------------------


def compute_keep_probs(freqs: np.ndarray, threshold: float = 1e-5) -> np.ndarray:
    ratio = threshold / freqs                              # (V,)
    keep = np.sqrt(ratio) + ratio                          # (V,)
    return np.minimum(keep, 1.0).astype(np.float32)        # (V,) clipped


# ---------------------------------------------------------------------------
# Negative sampling table
# ---------------------------------------------------------------------------
#
# Each word's sampling weight is f(w)^(3/4).  The 3/4 power compresses the
# Zipfian frequency distribution:
#
#   If f(w1)/f(w2) = 1000  then  (f(w1)/f(w2))^0.75 = 1000^0.75 ≈ 178
#
# This ~5.6× reduction in the ratio means rare words get sampled as negatives
# far more often than their raw frequency would dictate — essential because
# without the 3/4 power, almost all negatives would be "the", "of", "and",
# whose embeddings are already well-learned and provide near-zero gradient.
#
# Why a table and not np.random.choice with a weight vector?
#   np.random.choice with a probability vector performs a cumulative-sum binary
#   search — O(V) to build the CDF and O(log V) per draw.  At ~170M training
#   steps × 10 negatives = 1.7 billion draws even O(log V) adds up.
#   The table converts every draw to a single random integer index — O(1) with
#   no Python overhead beyond the np call.  The 400 MB table (1e8 int32) is a
#   one-time allocation that pays for itself within the first epoch.
#
# FIX #7 — table build now uses np.repeat (one NumPy call) instead of a
#   Python loop over V words.  The old approach iterated 71,000 times in
#   Python; np.repeat does the same work in a single C-level call.
# ---------------------------------------------------------------------------


class NegativeSampler:

    def __init__(
        self,
        vocab: Vocabulary,
        table_size: int = 100_000_000,
        threshold: float = 1e-5,
    ) -> None:
        self.vocab = vocab
        # threshold: subsampling threshold t from Mikolov 2013.
        # Words with frequency f > t are downsampled with probability
        # proportional to sqrt(t/f). Wiring it here ensures the CLI flag
        # --subsample-threshold actually affects training.
        self.keep_probs = compute_keep_probs(vocab.freqs, threshold=threshold)

        weights = np.power(vocab.freqs, 0.75)               # (V,)
        weights /= weights.sum()                             # normalise to sum=1

        counts = np.round(weights * table_size).astype(np.int64)
        counts = np.maximum(counts, 1)                       # every word gets ≥1 slot

        # FIX #7: replaced the Python loop with a single np.repeat call.
        # np.repeat(a, counts) produces an array where a[i] is repeated counts[i]
        # times — exactly what the old loop did, but ~50× faster at V=71k.
        self.table = np.repeat(
            np.arange(len(counts), dtype=np.int32), counts
        )                                                    # (≈table_size,) int32

        np.random.shuffle(self.table)

        # Precompute the fraction of the table occupied by each word.
        # Used in sample_negatives_batch to size the oversample buffer correctly
        # without a worst-case unbounded loop.
        table_len = len(self.table)
        self._center_fracs = counts.astype(np.float64) / table_len  # (V,)

    # -------------------------------------------------------------------------
    # Single-example sampler (used in test_gradients.py and as a fallback)
    # -------------------------------------------------------------------------

    def sample_negatives(self, center_idx: int, k: int) -> np.ndarray:
        # FIX #12: oversample size now derived from the actual table fraction of
        # the center word, so even "the" (which may occupy ~7% of the table)
        # gets a buffer large enough to reliably yield k valid negatives in one
        # pass without an unbounded loop.
        collision_prob = self._center_fracs[center_idx]
        # Expected valid fraction per draw = (1 - collision_prob).
        # To get k valid samples with high probability, draw k / (1-p) + margin.
        oversample = int(k / max(1.0 - collision_prob, 0.05)) + 10

        neg = np.empty(k, dtype=np.int32)
        filled = 0
        while filled < k:
            needed = k - filled
            candidates = self.table[
                np.random.randint(0, len(self.table), size=min(oversample, needed * 4))
            ]
            valid = candidates[candidates != center_idx]
            take = min(len(valid), needed)
            neg[filled : filled + take] = valid[:take]
            filled += take
        return neg

    # -------------------------------------------------------------------------
    # Batch sampler — new method added for batched training
    # -------------------------------------------------------------------------
    #
    # Why this is non-trivial:
    #   Each row of the batch has a *different* center word to exclude.  There is
    #   no single NumPy call that applies per-row exclusion masks with different
    #   values per row.  The loop below iterates B times (B=256), NOT V times —
    #   the expensive random draws happen outside the loop in one vectorised call.
    #
    # Strategy:
    #   1. Draw (B × oversample) indices in one np.randint call — O(1) overhead.
    #   2. Loop over B rows (cheap — just boolean indexing on a tiny array).
    #   3. Fall back to sample_negatives() for the rare case where a very
    #      frequent center word causes more collisions than the buffer allows.
    # -------------------------------------------------------------------------

    def sample_negatives_batch(
        self,
        center_batch: np.ndarray,    # (B,)
        k: int,
    ) -> np.ndarray:                 # (B, k)
        B = len(center_batch)

        # Size the oversample buffer using the worst collision rate in this batch.
        max_frac = float(self._center_fracs[center_batch].max())
        oversample = int(k / max(1.0 - max_frac, 0.05)) + 10

        # One vectorised random draw for the entire batch.
        raw = self.table[
            np.random.randint(0, len(self.table), size=(B, oversample))
        ]                                                    # (B, oversample)

        result = np.empty((B, k), dtype=np.int32)
        for b in range(B):                                   # B iterations, not V
            valid = raw[b, raw[b] != center_batch[b]]
            if len(valid) >= k:
                result[b] = valid[:k]
            else:
                # Fallback: center word is extremely frequent and the buffer
                # was insufficient.  sample_negatives handles the edge case.
                result[b] = self.sample_negatives(int(center_batch[b]), k)

        return result
