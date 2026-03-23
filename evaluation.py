# WHY THIS FILE EXISTS: Verifies that trained embeddings capture semantic structure via nearest neighbours, analogies, and 2D projection.
# MATHEMATICAL OBJECT IT COMPUTES:
#   (A) cos(v_i, v_j) = (v_i · v_j) / (‖v_i‖ · ‖v_j‖)  for all pairs — via normalised matrix multiply.
#   (B) argmax_w cos(w, b - a + c) — 3CosAdd; and 3CosMul multiplicative scoring.
#   (C) PCA via truncated SVD of the centred embedding matrix — projects R^d → R^2.
# KEY DESIGN DECISION: All operations are fully vectorised (no Python loops over vocabulary).
# NUMERICAL RISK: Division by zero in L2 normalisation for a zero-vector row (possible if a word was never updated); guarded with epsilon.

from __future__ import annotations

from typing import Optional

import numpy as np

from model import SGNSModel
from vocabulary import Vocabulary

# ---------------------------------------------------------------------------
# Cosine similarity
# ---------------------------------------------------------------------------
#
# Why cosine and not euclidean?
#   Word2Vec embeddings encode meaning in *direction*, not magnitude.
#   Two vectors pointing the same way but with different norms can represent
#   the same semantic concept — the norm is largely an artefact of word
#   frequency (frequent words get more gradient updates, growing their norm).
#   Cosine similarity normalises away this magnitude, measuring purely
#   directional agreement.
#
#   Euclidean distance conflates magnitude and direction: a rare word with a
#   small-norm vector would appear "close" to the origin but semantically
#   distant from everything.  Cosine avoids this failure mode.
# ---------------------------------------------------------------------------

NORM_EPS = 1e-8


def _normalise_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)        # (V, 1)
    return X / np.maximum(norms, NORM_EPS)                   # (V, d)


def nearest_neighbours(
    word: str,
    vocab: Vocabulary,
    model: SGNSModel,
    *,
    top_n: int = 10,
    W_norm: np.ndarray | None = None,
) -> list[tuple[str, float]]:
    idx = vocab.lookup(word)
    if idx is None:
        raise KeyError(f"'{word}' not in vocabulary")

    # W_norm can be passed in pre-computed when evaluating multiple words
    # against the same embedding matrix (e.g. the seed-word loop in main.py).
    # Falls back to computing it if not supplied — backward compatible.
    if W_norm is None:
        W_norm = _normalise_rows(model.W)                    # (V, d)
    query = W_norm[idx]                                      # (d,)
    sims = W_norm @ query                                    # (V,)

    sims[idx] = -np.inf
    top_n = min(top_n, vocab.size - 1)
    if top_n < 1:
        return []
    top_idx = np.argpartition(sims, -top_n)[-top_n:]         # unordered top-N
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]       # sort descending

    return [(vocab.word(int(i)), float(sims[i])) for i in top_idx]


# ---------------------------------------------------------------------------
# Word analogy — 3CosAdd
# ---------------------------------------------------------------------------
#
# The classic "king - man + woman ≈ queen" test.
#
# Method: find w* = argmax_{w ∉ {a,b,c}} cos(w, b - a + c)
#
# We exclude the three query words from results because they trivially
# score high — the question is asking "what word completes this relation?",
# and returning one of the inputs is not informative.
# ---------------------------------------------------------------------------


def analogy(
    word_a: str,
    word_b: str,
    word_c: str,
    vocab: Vocabulary,
    model: SGNSModel,
    *,
    top_n: int = 5,
) -> list[tuple[str, float]]:
    idx_a = vocab.lookup(word_a)
    idx_b = vocab.lookup(word_b)
    idx_c = vocab.lookup(word_c)
    if idx_a is None or idx_b is None or idx_c is None:
        missing = [w for w, i in [(word_a, idx_a), (word_b, idx_b), (word_c, idx_c)] if i is None]
        raise KeyError(f"Words not in vocabulary: {missing}")

    W_norm = _normalise_rows(model.W)                        # (V, d)
    target = W_norm[idx_b] - W_norm[idx_a] + W_norm[idx_c]  # (d,)
    target /= np.maximum(np.linalg.norm(target), NORM_EPS)   # normalise

    sims = W_norm @ target                                   # (V,)

    for exclude in (idx_a, idx_b, idx_c):
        sims[exclude] = -np.inf

    top_n = min(top_n, vocab.size - 3)
    if top_n < 1:
        return []
    top_idx = np.argpartition(sims, -top_n)[-top_n:]
    top_idx = top_idx[np.argsort(sims[top_idx])[::-1]]

    return [(vocab.word(int(i)), float(sims[i])) for i in top_idx]


# ---------------------------------------------------------------------------
# Word analogy — 3CosMul (Levy & Goldberg, 2014)
# ---------------------------------------------------------------------------
#
# 3CosAdd uses target = b - a + c (after row normalisation). If ‖b‖ ≫ ‖a‖, ‖c‖,
# the sum is dominated by b and argmax cos(w, target) approximates "words like b"
# instead of completing the relation a:b :: c:?.
#
# 3CosMul scores each candidate w by multiplicative cosine evidence:
#   score(w) ∝ cos(w,b)·cos(w,c) / (cos(w,a) + ε)
# so no single vector arithmetic term can swamp the others; ε floors the denominator
# when cos(w,a) is tiny (near-orthogonal a–w pairs).
#
# Raw cosines lie in [-1, 1]. The product cos(w,b)·cos(w,c) would change sign if
# either factor were negative, distorting ranking; shifting to [0, 1] via
# (cos+1)/2 makes both factors non-negative so the product reflects combined
# alignment strength (standard practice for 3CosMul).
# ---------------------------------------------------------------------------


def analogy_mul(
    word_a: str,
    word_b: str,
    word_c: str,
    vocab: Vocabulary,
    model: SGNSModel,
    *,
    top_n: int = 5,
    eps: float = 1e-3,
) -> list[tuple[str, float]]:
    idx_a = vocab.lookup(word_a)
    idx_b = vocab.lookup(word_b)
    idx_c = vocab.lookup(word_c)
    if idx_a is None or idx_b is None or idx_c is None:
        missing = [
            w for w, i in [(word_a, idx_a), (word_b, idx_b), (word_c, idx_c)] if i is None
        ]
        raise KeyError(f"Words not in vocabulary: {missing}")

    W_norm: np.ndarray = _normalise_rows(model.W)
    va: np.ndarray = W_norm[idx_a]
    vb: np.ndarray = W_norm[idx_b]
    vc: np.ndarray = W_norm[idx_c]

    sim_a: np.ndarray = W_norm @ va
    sim_b: np.ndarray = W_norm @ vb
    sim_c: np.ndarray = W_norm @ vc

    sim_a = (sim_a + 1.0) / 2.0
    sim_b = (sim_b + 1.0) / 2.0
    sim_c = (sim_c + 1.0) / 2.0

    scores: np.ndarray = (sim_b * sim_c) / (sim_a + eps)

    for exclude in (idx_a, idx_b, idx_c):
        scores[exclude] = -np.inf

    top_n = min(top_n, vocab.size - 3)
    if top_n < 1:
        return []
    top_idx = np.argpartition(scores, -top_n)[-top_n:]
    top_idx = top_idx[np.argsort(scores[top_idx])[::-1]]

    return [(vocab.word(int(i)), float(scores[i])) for i in top_idx]


# ---------------------------------------------------------------------------
# PCA via SVD
# ---------------------------------------------------------------------------
#
# Given data matrix X ∈ R^{n×d}, PCA projects to the top-k principal
# components.  We compute this via the economy SVD of the centred matrix:
#
#   X̃ = X - μ     (centring, μ = mean of rows)
#   X̃ = U Σ V^T   (economy SVD: U ∈ R^{n×d}, Σ ∈ R^{d×d}, V ∈ R^{d×d})
#
# The columns of V are the principal directions.  The projection is:
#   Z = X̃ V_k = U_k Σ_k    (taking first k columns)
#
# We use X̃ @ V_k^T equivalently.
#
# Why SVD instead of eigendecomposition of the covariance matrix X̃^T X̃?
#   Forming X̃^T X̃ squares the condition number:
#     κ(X̃^T X̃) = κ(X̃)²
#   For ill-conditioned data, this can push small eigenvalues below machine
#   epsilon, losing information.  SVD works directly on X̃ without squaring,
#   preserving numerical precision.  np.linalg.svd uses LAPACK's divide-and-
#   conquer algorithm (dgesdd), which is both stable and fast.
# ---------------------------------------------------------------------------


def pca_2d(
    model: SGNSModel,
    vocab: Vocabulary,
    *,
    words: Optional[list[str]] = None,
    max_words: int = 500,
) -> tuple[np.ndarray, list[str]]:
    if words is not None:
        indices = [vocab.lookup(w) for w in words]
        valid = [(w, i) for w, i in zip(words, indices) if i is not None]
        if not valid:
            raise ValueError("None of the requested words are in vocabulary")
        labels, idx = zip(*valid)
        labels = list(labels)
        X = model.W[np.array(idx)]                           # (n, d)
    else:
        n = min(max_words, vocab.size)
        labels = [vocab.word(i) for i in range(n)]
        X = model.W[:n]                                      # (n, d)

    X = X.astype(np.float64)
    X_centered = X - X.mean(axis=0, keepdims=True)           # (n, d)

    _, _, Vt = np.linalg.svd(X_centered, full_matrices=False)  # Vt: (d, d)
    coords = X_centered @ Vt[:2].T                           # (n, 2)

    return coords, labels


def pca_2d_with_explained_variance(
    model: SGNSModel,
    vocab: Vocabulary,
    *,
    words: list[str],
) -> tuple[np.ndarray, list[str], tuple[float, float]]:
    """
    PCA via truncated SVD on the requested words only.

    Scientific rationale: fitting PCA on only the displayed words (not the
    full 71k vocabulary) means the projection maximally separates the words
    we are studying, rather than being dominated by irrelevant variance from
    tens of thousands of other words.  The explained variance ratio is
    computed from the singular values of the centred sub-matrix.

    Returns:
        coords  : (n, 2) float64 — 2D PCA coordinates
        labels  : list[str]      — word for each row of coords
        ev      : (float, float) — (PC1_variance_ratio, PC2_variance_ratio)
                  both in [0,1], sum <= 1.0
    """
    indices = [vocab.lookup(w) for w in words]
    valid = [(w, i) for w, i in zip(words, indices) if i is not None]
    if not valid:
        raise ValueError("None of the requested words are in vocabulary")
    labels, idx = zip(*valid)
    labels = list(labels)
    X = model.W[np.array(idx)].astype(np.float64)
    X_centered = X - X.mean(axis=0, keepdims=True)
    _, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
    coords = X_centered @ Vt[:2].T
    denom = float(np.sum(s * s))
    if denom <= 0.0:
        ev = (0.0, 0.0)
    else:
        ev = (float(s[0]**2 / denom), float(s[1]**2 / denom))
    return coords, labels, ev
