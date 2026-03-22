# WHY THIS FILE EXISTS: Generates (center, context) training pairs from a token-id stream via a sliding window.
# MATHEMATICAL OBJECT IT COMPUTES: For each center position i, for each context position j in [i - w̃, i + w̃] \ {i}
#   where w̃ ~ Uniform(1, W), yield the pair (token[i], token[j]).
# KEY DESIGN DECISION: Python generator (not preloaded list) — a 17M-token corpus with window=5 produces ~170M pairs;
#   materializing them would require ~4 GB.  A generator uses O(|subsampled_corpus|) memory.
# Negatives are NOT generated here. The trainer collects a batch of (center,
# context) pairs and calls sampler.sample_negatives_batch() once per batch —
# one vectorised np.randint call instead of B separate Python calls.
# NUMERICAL RISK: None in this module — it is purely combinatorial.  Subsampling randomness lives in sampling.py.

from __future__ import annotations

from typing import Generator

import numpy as np

from sampling import NegativeSampler

# ---------------------------------------------------------------------------
# Dynamic window — why it matters
# ---------------------------------------------------------------------------
#
# Instead of always using the full window W, the original Mikolov C code samples
# a window size w̃ ~ Uniform(1, W) for *each* center word.  A context word at
# distance d from the center only appears when w̃ >= d, which happens with
# probability (W - d + 1) / W.  This creates a triangular weighting:
#
#   P(distance = 1) = W/W = 1.0
#   P(distance = 2) = (W-1)/W
#   ...
#   P(distance = W) = 1/W
#
# Nearby words are thus implicitly up-weighted without any explicit positional
# decay factor.  This is more principled than a hard rectangular window and
# cheaper than computing explicit distance weights.
# ---------------------------------------------------------------------------

Pair = tuple[int, int]


def generate_pairs(
    token_ids: np.ndarray,
    sampler: NegativeSampler,
    *,
    window_size: int = 5,
) -> Generator[Pair, None, None]:
    keep_probs = sampler.keep_probs                          # (V,)
    rng = np.random.random(len(token_ids)).astype(np.float32)
    mask = rng < keep_probs[token_ids]
    subsampled = token_ids[mask]                             # variable length

    n = len(subsampled)
    for i in range(n):
        center = int(subsampled[i])
        actual_window = np.random.randint(1, window_size + 1)
        lo = max(0, i - actual_window)
        hi = min(n, i + actual_window + 1)

        for j in range(lo, hi):
            if j == i:
                continue
            context = int(subsampled[j])
            yield center, context
