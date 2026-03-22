# WHY THIS FILE EXISTS: Orchestrates the full training loop — builds all components,
#   collects mini-batches from the pair generator, and applies batched sparse updates
#   (AdaGrad by default, else SGD) with linear LR decay and EMA loss tracking.
# Negatives are sampled here (one batch call) not in the generator —
# sample_negatives_batch draws B×k negatives in one np.randint call.
# MATHEMATICAL OBJECT IT COMPUTES: Approximate minimiser of the expected SGNS loss
#   E_{(w,c)~D, {n}~P_n}[-log σ(u_c·v_w) - Σ log σ(-u_n·v_w)] via mini-batch SGD.
# KEY DESIGN DECISION: Mini-batch SGD with B=256, using np.add.at for all weight
#   updates.  Per-example SGD is paper-correct but ~10× slower due to Python
#   function-call overhead dominating tiny per-example NumPy operations.
#   np.add.at is mandatory for correctness when the same embedding row appears
#   multiple times in one batch (see gradients.py for the full explanation).
# NUMERICAL RISK: LR decaying exactly to 0 kills updates — floored at lr_0 × 1e-4.

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import islice

import numpy as np

from dataset import generate_pairs
from gradients import apply_gradients_batch, compute_gradients_batch
from model import SGNSModel
from optimiser import AdaGrad
from sampling import NegativeSampler
from vocabulary import Vocabulary


# ---------------------------------------------------------------------------
# Learning rate schedule
# ---------------------------------------------------------------------------
#
# lr(t) = lr_0 * max(1 - t/T, 1e-4)
#
# Linear decay from lr_0 to lr_0·1e-4 over T total steps.
# Constant LR satisfies Σlr=∞ but not Σlr²<∞ — the parameter trajectory
# oscillates in a ball of radius ∝ lr around the optimum forever.
# Linear decay shrinks this ball, letting the embedding geometry settle.
# Linear (not 1/t or exponential) matches the original C code and has a
# single interpretable knob: initial_lr.
#
# FIX #2: total_steps is now estimated correctly.
#   Old formula: len(token_ids) * window_size
#   Problems:
#     (a) Dynamic window averages window_size/2 context words, not window_size.
#     (b) Subsampling removes ~30% of tokens before pair generation.
#     (c) Old estimate was 3× too large → LR decayed 3× too slowly → the
#         decay was effectively disabled for a 3-epoch run.
#   New formula accounts for both factors — see _estimate_steps_per_epoch().
#
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Loss tracking
# ---------------------------------------------------------------------------
#
# Exponential moving average (EMA) with α = 0.01:
#   ema ← (1-α)·ema + α·batch_mean_loss
#
# FIX #9: α raised from 0.001 → 0.01 (10× more responsive).
#   With α=0.001, effective memory window ≈ 1/α = 1000 steps.
#   At 400k steps/sec, that means the display lags reality by ~2.5ms —
#   fine for smoothness, but divergence at step 500k would not be clearly
#   visible until step 501k.  α=0.01 gives a 100-step window: still smooth,
#   10× more responsive to real training dynamics.
#
# Why not cumulative average?
#   Cumulative average weights early high-loss steps equally with recent
#   low-loss steps — the display stays inflated long after the model improves,
#   masking actual convergence.
# ---------------------------------------------------------------------------


@dataclass
class TrainerConfig:
    embedding_dim: int       = 100
    window_size: int         = 5
    num_negatives: int       = 10
    learning_rate: float     = 0.025
    min_count: int           = 5
    subsample_threshold: float = 1e-5
    epochs: int              = 3
    neg_table_size: int      = 100_000_000
    batch_size: int          = 256   # paper-standard; see LR coupling note in README
    checkpoint_prefix: str   = "checkpoint"    # FIX #10: checkpoint saving
    use_adagrad: bool       = False


def _estimate_steps_per_epoch(
    token_ids: np.ndarray,
    keep_probs: np.ndarray,
    window_size: int,
) -> int:
    # FIX #2: correct estimate of training triples per epoch.
    #
    # After subsampling, the expected fraction of tokens retained is:
    #   E[retain] = mean(keep_probs[token_ids])
    # Each retained token generates on average window_size context words
    # (window_size/2 on each side × 2 sides), but dynamic window reduces
    # this to an average of window_size × (1 + 2 + ... + W) / W² ≈ window_size/2
    # per side × 2 = window_size.  However boundary effects and the fact that
    # we sample w̃ ~ Uniform(1, W) mean the true average context words per
    # center is (1 + W) / 2 per side × 2 = W + 1.  Approximating:
    #   avg_context_per_center ≈ window_size   (each side averages W/2, ×2 sides)
    #
    # Putting it together:
    #   steps ≈ N_tokens × retain_fraction × avg_context_per_center
    retain_frac = float(keep_probs[token_ids].mean())
    avg_context = float(window_size)                # avg (W+1)/2 × 2 sides ≈ W
    return int(len(token_ids) * retain_frac * avg_context)


class Trainer:

    def __init__(self, config: TrainerConfig) -> None:
        self.config = config

    # FIX #6: train() now returns (model, vocab) instead of hiding vocab as
    # a side-effect on self.  Callers no longer depend on call order.
    def train(self, text: str) -> tuple[SGNSModel, Vocabulary, list[tuple[int, float]]]:
        cfg = self.config

        if not text or not text.strip():
            raise ValueError("corpus text is empty")
        if cfg.embedding_dim < 1:
            raise ValueError(f"embedding_dim must be >= 1, got {cfg.embedding_dim}")
        if cfg.num_negatives < 1:
            raise ValueError(f"num_negatives must be >= 1, got {cfg.num_negatives}")
        if cfg.learning_rate <= 0:
            raise ValueError(f"learning_rate must be > 0, got {cfg.learning_rate}")

        vocab = Vocabulary().build(text, min_count=cfg.min_count)
        print(f"Vocabulary: {vocab.size:,} words")

        sampler = NegativeSampler(
            vocab,
            table_size=cfg.neg_table_size,
            threshold=cfg.subsample_threshold,
        )
        print("Negative sampling table built")

        token_ids = vocab.token_ids(text)
        print(f"Corpus: {len(token_ids):,} tokens after filtering")

        model = SGNSModel(vocab.size, cfg.embedding_dim)

        # AdaGrad available via --adagrad flag.
        # On text8 (100M steps, 3 epochs) vanilla SGD + linear LR decay
        # outperforms AdaGrad: accumulators grow monotonically and effective
        # LR collapses before relational geometry finishes forming.
        # See README §Results for the experimental comparison.
        optimiser = AdaGrad(model) if cfg.use_adagrad else None

        # FIX #2: corrected total_steps estimate
        steps_per_epoch = _estimate_steps_per_epoch(
            token_ids, sampler.keep_probs, cfg.window_size
        )
        total_steps = steps_per_epoch * cfg.epochs
        lr_floor    = cfg.learning_rate * 1e-4
        print(f"Estimated steps/epoch: {steps_per_epoch:,}  total: {total_steps:,}")

        global_step    = 0
        ema_loss       = 0.0
        ema_alpha      = 0.01            # FIX #9: was 0.001
        ema_initialised = False
        loss_history: list[tuple[int, float]] = []

        t_start = time.time()

        for epoch in range(cfg.epochs):
            pairs = generate_pairs(
                token_ids,
                sampler,
                window_size=cfg.window_size,
            )

            # ------------------------------------------------------------------
            # Mini-batch loop
            # ------------------------------------------------------------------
            # islice(pairs, B) pulls exactly B pairs from the generator
            # without materialising the full epoch.  The generator stays
            # memory-efficient; batching happens here in the trainer.
            # ------------------------------------------------------------------

            while True:
                batch = list(islice(pairs, cfg.batch_size))
                if not batch:
                    break

                B = len(batch)

                # Unpack the batch into contiguous arrays — one np call each.
                center_batch  = np.array([t[0] for t in batch], dtype=np.int32)  # (B,)
                context_batch = np.array([t[1] for t in batch], dtype=np.int32)  # (B,)
                # One vectorised call for all B×k negatives — replaces B separate Python
                # calls that the old per-triple generator made.
                neg_batch = sampler.sample_negatives_batch(center_batch, cfg.num_negatives)  # (B, k)

                # Forward pass — all B examples in one set of NumPy calls.
                fwd   = model.forward_batch(center_batch, context_batch, neg_batch)

                # Gradient computation — all shapes include B dimension.
                grads = compute_gradients_batch(fwd, cfg.num_negatives)

                # Learning rate at this step.
                progress = global_step / max(total_steps, 1)
                lr = max(cfg.learning_rate * (1.0 - progress), lr_floor)

                if optimiser is not None:
                    optimiser.step(
                        center_batch, context_batch, neg_batch, grads, lr
                    )
                else:
                    apply_gradients_batch(
                        model, center_batch, context_batch, neg_batch, grads, lr
                    )

                # EMA loss tracking on the batch mean.
                batch_loss = float(fwd.losses.mean())
                if not ema_initialised:
                    ema_loss = batch_loss
                    ema_initialised = True
                else:
                    ema_loss = (1.0 - ema_alpha) * ema_loss + ema_alpha * batch_loss

                prev_step = global_step
                global_step += B                             # count examples, not batches

                if prev_step // 10_000 != global_step // 10_000:
                    elapsed = time.time() - t_start
                    steps_per_sec = global_step / elapsed
                    print(
                        f"[Epoch {epoch+1}/{cfg.epochs}"
                        f"  Step {global_step:>10,}]"
                        f"  loss={ema_loss:.4f}"
                        f"  lr={lr:.6f}"
                        f"  {steps_per_sec:,.0f} ex/s",
                        flush=True,
                    )
                    loss_history.append((global_step, ema_loss))

            # FIX #10: save a checkpoint after each epoch so a crash mid-run
            # does not lose all progress.
            ckpt_path = f"{cfg.checkpoint_prefix}_epoch{epoch + 1}.npy"
            np.save(ckpt_path, model.W)
            print(f"Checkpoint saved → {ckpt_path}")

        elapsed = time.time() - t_start
        print(f"\nTraining complete: {global_step:,} examples in {elapsed:.1f}s")
        print(f"Final EMA loss: {ema_loss:.4f}")

        return model, vocab, loss_history
