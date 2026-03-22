# WHY THIS FILE EXISTS: Holds the two embedding matrices and both forward passes —
#   single-example (used in tests) and batched (used in training).
# MATHEMATICAL OBJECT IT COMPUTES:
#   L = -log σ(u_o · v_c) - Σ_{j=1}^{k} log σ(-u_j · v_c)
#   where v_c = W[center], u_o = W'[context], u_j = W'[neg_j], σ is logistic sigmoid.
# KEY DESIGN DECISION: Two separate matrices W (input/center) and W' (output/context).
#   Levy & Goldberg 2014 show SGNS implicitly factorises a shifted PMI matrix M ≈ W · W'^T.
#   Using one matrix would force M = W · W^T (symmetric), which cannot represent
#   asymmetric co-occurrence patterns and causes self-collision gradient conflicts.
# NUMERICAL RISK: sigmoid overflow — handled by piecewise stable implementation.
#   log(0) in loss — eliminated by switching to np.logaddexp (no clamping needed).

from __future__ import annotations

from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Numerically stable sigmoid
# ---------------------------------------------------------------------------
#
# Naive: σ(x) = 1 / (1 + exp(-x))
#   Fails for x << 0: exp(-x) = exp(800) → inf → division yields nan.
#
# Stable piecewise strategy:
#   x >= 0:  exp(-x) ∈ (0, 1] — safe, compute 1/(1+exp(-x)) directly.
#   x <  0:  exp(x)  ∈ (0, 1) — safe, rewrite as exp(x)/(1+exp(x)).
#
# Both branches avoid computing exp of a large positive number.
# For |x| > ~20 the result saturates to 0 or 1 in float32 — fine, because
# gradients vanish naturally at saturation.
# ---------------------------------------------------------------------------


def sigmoid(x: np.ndarray) -> np.ndarray:
    out = np.empty_like(x)
    pos = x >= 0
    neg = ~pos
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))              # x >= 0 branch
    exp_x = np.exp(x[neg])
    out[neg] = exp_x / (1.0 + exp_x)                       # x <  0 branch
    return out


# ---------------------------------------------------------------------------
# Forward-pass result bundles
# ---------------------------------------------------------------------------

class ForwardResult(NamedTuple):
    """Single-example forward pass result — used in gradient tests."""
    loss: float
    center_vec: np.ndarray          # (d,)
    context_vecs: np.ndarray        # (k+1, d)
    probs: np.ndarray               # (k+1,)


class BatchForwardResult(NamedTuple):
    """Batched forward pass result — used in the training loop."""
    losses: np.ndarray              # (B,)   per-example losses
    center_vecs: np.ndarray         # (B, d)
    context_vecs: np.ndarray        # (B, k+1, d)
    probs: np.ndarray               # (B, k+1)


# ---------------------------------------------------------------------------
# Embedding matrices + forward computation
# ---------------------------------------------------------------------------
#
# Initialization:
#
# W  (input/center embeddings): Uniform[-0.5/d, 0.5/d]
#   Random init breaks symmetry — if all rows are identical, all gradients
#   are identical, and the symmetry never breaks.  The scale 0.5/d ensures
#   the initial dot product v_c · u_o is O(1/d) small, placing σ near 0.5
#   (the maximum-gradient point) from step 1.
#
# W' (output/context embeddings): zeros — following the original Mikolov C code.
#   This is safe despite the symmetry argument above because W is random:
#   the first dot product v_c · 0 = 0, σ(0) = 0.5, and the gradient of W'
#   at step 1 is (0.5 - label) * v_c — non-zero because v_c ≠ 0.
#   Each W' row immediately diverges from zero in a direction determined by
#   its first center-word vector, breaking symmetry via W's randomness.
#   FIX #3: previous comment incorrectly implied both matrices should be
#   random.  The asymmetric init is intentional and paper-correct.
#
# Why float32?
#   Two (71k × 100) matrices in float32 ≈ 54 MB; float64 doubles that.
#   SGD noise (~1e-1) dominates float32 rounding error (~1e-7), so the
#   extra precision of float64 buys nothing.
# ---------------------------------------------------------------------------


class SGNSModel:

    def __init__(self, vocab_size: int, embedding_dim: int) -> None:
        scale = 0.5 / embedding_dim
        self.W = np.random.uniform(
            -scale, scale, size=(vocab_size, embedding_dim)
        ).astype(np.float32)                                 # (V, d) — input embeddings
        self.W_ = np.zeros(
            (vocab_size, embedding_dim), dtype=np.float32
        )                                                    # (V, d) — output embeddings

    # -------------------------------------------------------------------------
    # Single-example forward pass
    # Kept for use in gradient verification tests (test_gradients.py).
    # Not used in the main training loop — use forward_batch() there.
    # -------------------------------------------------------------------------

    def forward(
        self,
        center_idx: int,
        context_idx: int,
        neg_indices: np.ndarray,         # (k,)
    ) -> ForwardResult:
        v_c = self.W[center_idx]                             # (d,)
        u_o = self.W_[context_idx]                           # (d,)
        u_neg = self.W_[neg_indices]                         # (k, d)

        context_vecs = np.vstack([u_o[np.newaxis, :], u_neg])  # (k+1, d)
        scores = context_vecs @ v_c                          # (k+1,)
        probs = sigmoid(scores)                              # (k+1,)

        # FIX #11: replaced np.log(np.clip(sigmoid(x))) with np.logaddexp.
        #
        # log σ(x)  = -log(1 + exp(-x)) = -logaddexp(0, -x)
        # log σ(-x) = -log(1 + exp( x)) = -logaddexp(0,  x)  [= log(1-σ(x))]
        #
        # np.logaddexp is numerically stable by construction — it uses the
        # log-sum-exp identity internally.  No clamping, no LOG_CLAMP constant,
        # no silent precision loss when σ(x) saturates to exactly 0 or 1.
        pos_log = -float(np.logaddexp(0.0, -scores[0]))     # log σ(s_pos)
        neg_log = -np.logaddexp(0.0, scores[1:])             # log σ(-s_neg), shape (k,)
        loss = float(-pos_log - neg_log.sum())

        return ForwardResult(
            loss=loss,
            center_vec=v_c,
            context_vecs=context_vecs,
            probs=probs,
        )

    # -------------------------------------------------------------------------
    # Batched forward pass — used in the training loop
    # -------------------------------------------------------------------------
    #
    # Processing B examples simultaneously amortises NumPy dispatch overhead.
    # For a single example the (k+1, d) matmul does 1,100 FLOPs but incurs
    # ~5 μs of Python/NumPy overhead — a 50× overhead-to-work ratio.
    # For B=256 the (B, k+1, d) einsum does 281,600 FLOPs for the same 5 μs
    # overhead — the ratio inverts and NumPy's BLAS kernel runs efficiently.
    #
    # Shape legend (B=batch, d=embed_dim, k=num_negatives):
    #   center_batch : (B,)     — indices into W
    #   context_batch: (B,)     — indices into W'  (positive contexts)
    #   neg_batch    : (B, k)   — indices into W'  (negative samples)
    # -------------------------------------------------------------------------

    def forward_batch(
        self,
        center_batch: np.ndarray,        # (B,)
        context_batch: np.ndarray,       # (B,)
        neg_batch: np.ndarray,           # (B, k)
    ) -> BatchForwardResult:
        v_c   = self.W[center_batch]                         # (B, d)
        u_o   = self.W_[context_batch]                       # (B, d)
        u_neg = self.W_[neg_batch]                           # (B, k, d)

        # Stack positive and negative context vectors along axis 1.
        # Row 0 of each example is the positive context; rows 1..k are negatives.
        context_vecs = np.concatenate(
            [u_o[:, np.newaxis, :], u_neg], axis=1
        )                                                    # (B, k+1, d)

        # Scores: for each example b, dot each context vector with its center.
        # einsum 'bkd,bd->bk': contracts over d for each (b, k) pair.
        scores = np.einsum('bkd,bd->bk', context_vecs, v_c) # (B, k+1)
        probs  = sigmoid(scores)                             # (B, k+1)

        # FIX #11 applied to batch: logaddexp instead of log(clip(sigmoid)).
        # pos: log σ(s_pos)  for each example — shape (B,)
        # neg: log σ(-s_neg) for each negative — shape (B, k)
        pos_log = -np.logaddexp(0.0, -scores[:, 0])         # (B,)
        neg_log = -np.logaddexp(0.0,  scores[:, 1:])        # (B, k)
        losses  = -(pos_log + neg_log.sum(axis=1))          # (B,)

        return BatchForwardResult(
            losses=losses,
            center_vecs=v_c,
            context_vecs=context_vecs,
            probs=probs,
        )
