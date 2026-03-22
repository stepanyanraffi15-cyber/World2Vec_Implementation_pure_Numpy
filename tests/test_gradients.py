# WHY THIS FILE EXISTS: Verifies that every analytical gradient in gradients.py
#   matches its finite-difference (numerical) approximation to within tolerance.
#   This is the gold-standard check for backpropagation correctness — if the
#   analytical and numerical gradients agree, the derivation is provably correct.
#
# METHOD: Central finite differences.
#   For parameter θ_i:
#     numerical gradient ≈ [L(θ_i + ε) - L(θ_i - ε)] / (2ε)
#   Central differences have O(ε²) error vs O(ε) for one-sided — better accuracy
#   for the same ε.  We use ε = 1e-4, tolerance = 1e-3 (float32 limits precision).
#
# WHAT IS VERIFIED:
#   1. grad_center     — ∂L/∂v_c    for all d dimensions
#   2. grad_contexts[0] — ∂L/∂u_o   (positive context)
#   3. grad_contexts[1] — ∂L/∂u_1   (first negative)
#   4. grad_contexts[k] — ∂L/∂u_k   (last negative, boundary check)
#
# HOW TO RUN:
#   From the project root:  python -m pytest tests/ -v
#   Or directly:            python tests/test_gradients.py

from __future__ import annotations

import os
import sys

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from gradients import compute_gradients
from model import SGNSModel


EPS       = 1e-4
TOLERANCE = 1e-5


def numerical_grad_row(
    model: SGNSModel,
    matrix: np.ndarray,
    row_idx: int,
    center_idx: int,
    context_idx: int,
    neg_indices: np.ndarray,
) -> np.ndarray:
    d = matrix.shape[1]
    numerical = np.zeros(d, dtype=np.float64)
    original = matrix[row_idx].copy()

    for i in range(d):
        matrix[row_idx] = original
        matrix[row_idx, i] += EPS
        loss_plus = model.forward(center_idx, context_idx, neg_indices).loss

        matrix[row_idx] = original
        matrix[row_idx, i] -= EPS
        loss_minus = model.forward(center_idx, context_idx, neg_indices).loss

        numerical[i] = (loss_plus - loss_minus) / (2.0 * EPS)

    matrix[row_idx] = original
    return numerical


def make_model_and_example(seed: int = 0):
    np.random.seed(seed)
    vocab_size = 50
    embedding_dim = 8
    num_negatives = 5

    model = SGNSModel(vocab_size, embedding_dim)
    model.W = model.W.astype(np.float64)
    model.W_ = np.random.uniform(-0.1, 0.1, (vocab_size, embedding_dim))

    center_idx = 3
    context_idx = 17
    neg_indices = np.array([2, 8, 21, 35, 44], dtype=np.int32)

    return model, center_idx, context_idx, neg_indices, num_negatives


def test_grad_center():
    model, center, context, negs, k = make_model_and_example(seed=1)

    fwd = model.forward(center, context, negs)
    grads = compute_gradients(fwd, k)
    num = numerical_grad_row(model, model.W, center, center, context, negs)

    max_err = np.abs(grads.grad_center.astype(np.float64) - num).max()
    assert max_err < TOLERANCE, (
        f"grad_center max error {max_err:.2e} exceeds tolerance {TOLERANCE:.2e}\n"
        f"  analytical: {grads.grad_center}\n"
        f"  numerical:  {num}"
    )


def test_grad_positive_context():
    model, center, context, negs, k = make_model_and_example(seed=2)

    fwd = model.forward(center, context, negs)
    grads = compute_gradients(fwd, k)
    num = numerical_grad_row(model, model.W_, context, center, context, negs)

    max_err = np.abs(grads.grad_contexts[0].astype(np.float64) - num).max()
    assert max_err < TOLERANCE, (
        f"grad_contexts[0] (positive) max error {max_err:.2e} exceeds tolerance\n"
        f"  analytical: {grads.grad_contexts[0]}\n"
        f"  numerical:  {num}"
    )


def test_grad_first_negative():
    model, center, context, negs, k = make_model_and_example(seed=3)

    fwd = model.forward(center, context, negs)
    grads = compute_gradients(fwd, k)
    num = numerical_grad_row(model, model.W_, negs[0], center, context, negs)

    max_err = np.abs(grads.grad_contexts[1].astype(np.float64) - num).max()
    assert max_err < TOLERANCE, (
        f"grad_contexts[1] (neg 0) max error {max_err:.2e} exceeds tolerance\n"
        f"  analytical: {grads.grad_contexts[1]}\n"
        f"  numerical:  {num}"
    )


def test_grad_last_negative():
    model, center, context, negs, k = make_model_and_example(seed=4)

    fwd = model.forward(center, context, negs)
    grads = compute_gradients(fwd, k)
    num = numerical_grad_row(model, model.W_, negs[-1], center, context, negs)

    max_err = np.abs(grads.grad_contexts[-1].astype(np.float64) - num).max()
    assert max_err < TOLERANCE, (
        f"grad_contexts[-1] (neg k) max error {max_err:.2e} exceeds tolerance\n"
        f"  analytical: {grads.grad_contexts[-1]}\n"
        f"  numerical:  {num}"
    )


def test_all_negatives():
    model, center, context, negs, k = make_model_and_example(seed=5)

    fwd = model.forward(center, context, negs)
    grads = compute_gradients(fwd, k)

    for j, neg_idx in enumerate(negs):
        num = numerical_grad_row(model, model.W_, neg_idx, center, context, negs)
        analytical = grads.grad_contexts[j + 1].astype(np.float64)
        max_err = np.abs(analytical - num).max()
        assert max_err < TOLERANCE, (
            f"grad_contexts[{j+1}] (neg {j}) max error {max_err:.2e}\n"
            f"  neg_idx={neg_idx}\n"
            f"  analytical: {analytical}\n"
            f"  numerical:  {num}"
        )


def test_loss_is_positive():
    model, center, context, negs, k = make_model_and_example(seed=6)
    fwd = model.forward(center, context, negs)
    assert fwd.loss >= 0.0, f"Loss should be ≥ 0, got {fwd.loss}"


def test_loss_decreases_with_gradient_step():
    model, center, context, negs, k = make_model_and_example(seed=7)
    lr = 0.1

    fwd_before = model.forward(center, context, negs)
    grads = compute_gradients(fwd_before, k)

    model.W[center] -= lr * grads.grad_center
    model.W_[context] -= lr * grads.grad_contexts[0]
    model.W_[negs] -= lr * grads.grad_contexts[1:]

    fwd_after = model.forward(center, context, negs)
    assert fwd_after.loss < fwd_before.loss, (
        f"Loss should decrease after gradient step.\n"
        f"  before: {fwd_before.loss:.6f}\n"
        f"  after:  {fwd_after.loss:.6f}"
    )


if __name__ == "__main__":
    tests = [
        test_grad_center,
        test_grad_positive_context,
        test_grad_first_negative,
        test_grad_last_negative,
        test_all_negatives,
        test_loss_is_positive,
        test_loss_decreases_with_gradient_step,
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
