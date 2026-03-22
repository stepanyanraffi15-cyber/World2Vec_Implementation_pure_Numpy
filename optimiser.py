# WHY THIS FILE EXISTS: Implements AdaGrad adaptive learning rates for sparse
#   embedding updates. Per-parameter LR is essential for word2vec because word
#   frequency spans 6 orders of magnitude — "the" vs "photosynthesis" should
#   not receive identical step sizes.
# MATHEMATICAL OBJECT: h_{i,t} = Σ g_{i,τ}² for τ ≤ t; w update = -lr/√h * g
# KEY DESIGN DECISION: Accumulators are float32 and initialised to zero.
#   The eps floor (1e-8) prevents division by zero at the first update.
# NUMERICAL RISK: h grows monotonically — in very long training runs (100M+
#   steps) sqrt(h) can become large and effective LR vanishes. This is the known
#   AdaGrad dying-LR problem. It is acceptable for word2vec (training is finite)
#   but would require AdaDelta or Adam for indefinite training.

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from gradients import BatchGradients

if TYPE_CHECKING:
    from model import SGNSModel


class AdaGrad:

    def __init__(self, model: SGNSModel, eps: float = 1e-8) -> None:
        if eps <= 0:
            raise ValueError(f"eps must be > 0, got {eps}")
        self._model: SGNSModel = model
        self._eps: float = float(eps)
        v, d = model.W.shape
        self.H_W: np.ndarray = np.zeros((v, d), dtype=np.float32)
        self.H_W_: np.ndarray = np.zeros((v, d), dtype=np.float32)

    def step(
        self,
        center_batch: np.ndarray,
        context_batch: np.ndarray,
        neg_batch: np.ndarray,
        grads: BatchGradients,
        lr: float,
    ) -> None:
        model = self._model
        eps = self._eps
        d = grads.grad_centers.shape[1]

        grad_centers: np.ndarray = grads.grad_centers
        grad_pos: np.ndarray = grads.grad_contexts[:, 0, :]
        neg_flat: np.ndarray = neg_batch.ravel()
        grad_neg_flat: np.ndarray = grads.grad_contexts[:, 1:, :].reshape(-1, d)

        # grad_centers shape:           (B, d)
        # grad_centers ** 2 shape:      (B, d)
        # H_W[center_batch] shape:      (B, d)   — before update
        # After np.add.at(H_W, center_batch, grad_centers**2):
        #   H_W rows at center_batch indices have squared grads accumulated
        # effective_lr_center shape:    (B, d)   — lr / (sqrt(H_W[center_batch]) + eps)
        # Update: np.add.at(W, center_batch, -effective_lr_center * grad_centers)
        #
        # For negatives:
        # grad_neg_flat shape:          (B*k, d)   — grad_contexts[:,1:,:].reshape(-1,d)
        # neg_flat shape:               (B*k,)     — neg_batch.ravel()
        # np.add.at(H_W_, neg_flat, grad_neg_flat**2)
        # effective_lr_neg:             (B*k, d)
        # np.add.at(W_, neg_flat, -effective_lr_neg * grad_neg_flat)

        np.add.at(self.H_W, center_batch, grad_centers * grad_centers)
        h_c: np.ndarray = self.H_W[center_batch]
        effective_lr_center = (lr / (np.sqrt(h_c.astype(np.float64)) + eps)).astype(
            np.float32
        )
        np.add.at(model.W, center_batch, -effective_lr_center * grad_centers)

        np.add.at(self.H_W_, context_batch, grad_pos * grad_pos)
        h_p: np.ndarray = self.H_W_[context_batch]
        effective_lr_pos = (lr / (np.sqrt(h_p.astype(np.float64)) + eps)).astype(
            np.float32
        )
        np.add.at(model.W_, context_batch, -effective_lr_pos * grad_pos)

        np.add.at(self.H_W_, neg_flat, grad_neg_flat * grad_neg_flat)
        h_n: np.ndarray = self.H_W_[neg_flat]
        effective_lr_neg = (lr / (np.sqrt(h_n.astype(np.float64)) + eps)).astype(
            np.float32
        )
        np.add.at(model.W_, neg_flat, -effective_lr_neg * grad_neg_flat)
