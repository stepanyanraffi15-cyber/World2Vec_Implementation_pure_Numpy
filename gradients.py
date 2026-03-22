# WHY THIS FILE EXISTS: Derives and computes all SGNS gradients from first principles,
#   then applies sparse weight updates — for both single-example and batched training.
# MATHEMATICAL OBJECT IT COMPUTES:
#   ∂(-J)/∂v_c,  ∂(-J)/∂u_i  for i ∈ {positive context} ∪ {negatives}
#   where J = log σ(u_o·v_c) + Σ_j log σ(-u_j·v_c)
# KEY DESIGN DECISION: Vectorised stacked-label form — one einsum computes all
#   context gradients simultaneously for the whole batch.
# NUMERICAL RISK: None beyond what sigmoid already handles; all intermediates are
#   bounded products of σ-values and embedding vectors.

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from model import BatchForwardResult, ForwardResult

# FIX #5: removed the deferred `from model import SGNSModel` that lived inside
# apply_gradients().  That import existed only to break a circular dependency
# that was caused by importing SGNSModel at module level.  The fix: use
# TYPE_CHECKING (evaluated only by type checkers, never at runtime) so the
# annotation works without creating a runtime circular import.
if TYPE_CHECKING:
    from model import SGNSModel


# ===========================================================================
# FULL GRADIENT DERIVATION — unchanged, reproduced here for reference
# ===========================================================================
#
# Objective (to maximise):
#   J = log σ(s₀) + Σ_{j=1}^{k} log σ(-sⱼ)
#
# where s₀ = u_o · v_c  (positive score)
#       sⱼ = u_j · v_c  (negative score j)
#
# We minimise L = -J, so ∂L/∂θ = -∂J/∂θ.
#
# ---- Step 1: derivative of log σ ----
#
#   d/dx log σ(x)  = 1 - σ(x)
#   d/dx log σ(-x) = -σ(x)              [using σ(-x) = 1 - σ(x)]
#
# ---- Step 2: gradients w.r.t. scores ----
#
#   ∂J/∂s₀ = 1 - σ(s₀)
#   ∂J/∂sⱼ = -σ(sⱼ)
#
# ---- Step 3: chain rule to embeddings (s_i = u_i · v_c) ----
#
#   ∂J/∂v_c = (1-σ(s₀))·u_o + Σⱼ (-σ(sⱼ))·u_j
#   ∂J/∂u_o = (1-σ(s₀))·v_c
#   ∂J/∂u_j = -σ(sⱼ)·v_c
#
# ---- Step 4: loss gradients (negate) ----
#
#   ∂L/∂v_c = (σ(s₀)-1)·u_o + Σⱼ σ(sⱼ)·u_j
#   ∂L/∂u_o = (σ(s₀)-1)·v_c
#   ∂L/∂u_j = σ(sⱼ)·v_c
#
# ---- Step 5: unified vectorised form ----
#
#   Labels:      y = [1, 0, ..., 0]         shape (k+1,)
#   Error:       e = σ(s) - y               shape (k+1,)
#
#   ∂L/∂v_c = e @ U         shape (d,)      [Σᵢ eᵢ·uᵢ]
#   ∂L/∂U   = e[:,None] * v_c[None,:]       shape (k+1, d)
#
# Proof of equivalence:
#   i=0 (positive): e₀ = σ(s₀)-1  →  e₀·u_o = (σ(s₀)-1)·u_o  ✓
#   i>0 (negative): eⱼ = σ(sⱼ)-0  →  eⱼ·u_j = σ(sⱼ)·u_j      ✓
#
# ---- Batch extension ----
#
#   For B examples simultaneously, all shapes gain a leading B dimension:
#     labels:   (B, k+1)
#     error:    (B, k+1)        e[b] = σ(s[b]) - y[b]
#     ∂L/∂V_c:  (B, d)          einsum 'bk,bkd->bd' of error and context_vecs
#     ∂L/∂U:    (B, k+1, d)     error[:,:,None] * center_vecs[:,None,:]
#
# ---- Why np.add.at is mandatory for batch updates ----
#
#   In a batch of B=256 examples the same center-word index may appear many
#   times (e.g. "the" appears in ~7% of windows → ~18 times per batch).
#   Plain indexed assignment W[idx] -= grad is *buffered*: NumPy reads the
#   current value of W[idx] once, computes all updates for that index in the
#   buffer, and writes only the LAST one.  All but one gradient is silently
#   discarded — a correctness bug, not a speed tradeoff.
#   np.add.at is *unbuffered*: each (index, gradient) pair is applied
#   sequentially regardless of duplicates.  This is the only correct update
#   rule when a single embedding row appears multiple times in one batch.
# ===========================================================================


class Gradients(NamedTuple):
    grad_center: np.ndarray       # (d,)
    grad_contexts: np.ndarray     # (k+1, d)


class BatchGradients(NamedTuple):
    grad_centers: np.ndarray      # (B, d)
    grad_contexts: np.ndarray     # (B, k+1, d)


# ---------------------------------------------------------------------------
# Single-example gradient computation (kept for gradient tests)
# ---------------------------------------------------------------------------

def compute_gradients(fwd: ForwardResult, num_negatives: int) -> Gradients:
    labels = np.zeros(num_negatives + 1, dtype=np.float32)  # (k+1,)
    labels[0] = 1.0

    error = fwd.probs - labels                               # (k+1,)

    grad_center   = error @ fwd.context_vecs                 # (d,)
    grad_contexts = error[:, np.newaxis] * fwd.center_vec[np.newaxis, :]  # (k+1, d)

    return Gradients(grad_center=grad_center, grad_contexts=grad_contexts)


def apply_gradients(
    model: "SGNSModel",
    center_idx: int,
    context_idx: int,
    neg_indices: np.ndarray,
    grads: Gradients,
    lr: float,
) -> None:
    # Single-example: no duplicate indices within one step, so plain
    # indexed assignment is correct (no np.add.at needed here).
    model.W[center_idx]  -= lr * grads.grad_center           # 1 row of W
    model.W_[context_idx] -= lr * grads.grad_contexts[0]     # 1 row of W'
    model.W_[neg_indices] -= lr * grads.grad_contexts[1:]    # k rows of W'


# ---------------------------------------------------------------------------
# Batched gradient computation + update — used in training loop
# ---------------------------------------------------------------------------

def compute_gradients_batch(fwd: BatchForwardResult, num_negatives: int) -> BatchGradients:
    B = fwd.probs.shape[0]

    labels = np.zeros((B, num_negatives + 1), dtype=np.float32)  # (B, k+1)
    labels[:, 0] = 1.0

    error = fwd.probs - labels                               # (B, k+1)

    # Gradient w.r.t. each center vector:
    #   for each example b: ∂L/∂v_c[b] = Σᵢ error[b,i] * context_vecs[b,i]
    #   einsum 'bk,bkd->bd' contracts over the k+1 context dimension.
    grad_centers = np.einsum('bk,bkd->bd', error, fwd.context_vecs)  # (B, d)

    # Gradient w.r.t. each context vector:
    #   for each (b, i): ∂L/∂u[b,i] = error[b,i] * v_c[b]
    #   outer product across the d dimension.
    grad_contexts = (
        error[:, :, np.newaxis] * fwd.center_vecs[:, np.newaxis, :]
    )                                                        # (B, k+1, d)

    return BatchGradients(grad_centers=grad_centers, grad_contexts=grad_contexts)


def apply_gradients_batch(
    model: "SGNSModel",
    center_batch: np.ndarray,            # (B,)
    context_batch: np.ndarray,           # (B,)
    neg_batch: np.ndarray,               # (B, k)
    grads: BatchGradients,
    lr: float,
) -> None:
    d = grads.grad_centers.shape[1]

    # --- Center embeddings ---
    # np.add.at required: the same center-word index may appear multiple
    # times in center_batch (e.g. "the" in many windows of one batch).
    # Plain W[center_batch] -= ... would silently drop all but the last
    # gradient for each duplicate index.
    np.add.at(model.W, center_batch, -lr * grads.grad_centers)

    # --- Positive context embeddings ---
    # Same duplicate risk: "the" may appear as positive context word too.
    np.add.at(model.W_, context_batch, -lr * grads.grad_contexts[:, 0, :])

    # --- Negative context embeddings ---
    # neg_batch is (B, k) — flatten to (B*k,) for np.add.at.
    # grad_contexts[:, 1:, :] is (B, k, d) — flatten to (B*k, d).
    neg_flat      = neg_batch.ravel()                        # (B*k,)
    grad_neg_flat = grads.grad_contexts[:, 1:, :].reshape(-1, d)  # (B*k, d)
    np.add.at(model.W_, neg_flat, -lr * grad_neg_flat)
