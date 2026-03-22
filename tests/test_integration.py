from __future__ import annotations

import os
import sys
from itertools import islice

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np

from dataset import generate_pairs
from gradients import compute_gradients_batch
from model import SGNSModel
from optimiser import AdaGrad
from sampling import NegativeSampler
from vocabulary import Vocabulary


def _corpus_synth() -> str:
    letters = "abcdefghijklmnopqrst"
    return " ".join(letters[i % 20] for i in range(8_000))


def test_loss_decreases_over_training() -> None:
    np.random.seed(0)
    corpus = _corpus_synth()
    vocab = Vocabulary().build(corpus, min_count=1)
    sampler = NegativeSampler(vocab, table_size=8000, threshold=1e-5)
    token_ids = vocab.token_ids(corpus)
    model = SGNSModel(vocab.size, embedding_dim=10)
    optimiser = AdaGrad(model)
    batch_size = 32
    num_negatives = 2
    learning_rate = 0.1
    lr_floor = learning_rate * 1e-4
    total_steps_guess = max(len(token_ids) * 5, 1)
    pairs = generate_pairs(token_ids, sampler, window_size=5)
    ema_alpha = 0.01
    ema_loss = 0.0
    ema_initialized = False
    initial_loss = 0.0
    global_step = 0
    while True:
        batch = list(islice(pairs, batch_size))
        if not batch:
            break
        B = len(batch)
        center_batch = np.array([t[0] for t in batch], dtype=np.int32)
        context_batch = np.array([t[1] for t in batch], dtype=np.int32)
        neg_batch = sampler.sample_negatives_batch(center_batch, num_negatives)
        fwd = model.forward_batch(center_batch, context_batch, neg_batch)
        grads = compute_gradients_batch(fwd, num_negatives)
        progress = global_step / total_steps_guess
        lr = max(learning_rate * (1.0 - progress), lr_floor)
        optimiser.step(center_batch, context_batch, neg_batch, grads, lr)
        batch_loss = float(fwd.losses.mean())
        if not ema_initialized:
            ema_loss = batch_loss
            initial_loss = batch_loss
            ema_initialized = True
        else:
            ema_loss = (1.0 - ema_alpha) * ema_loss + ema_alpha * batch_loss
        global_step += B
    assert ema_loss < initial_loss


def test_embeddings_change_after_training() -> None:
    np.random.seed(1)
    corpus = _corpus_synth()
    vocab = Vocabulary().build(corpus, min_count=1)
    sampler = NegativeSampler(vocab, table_size=8000, threshold=1e-5)
    token_ids = vocab.token_ids(corpus)
    model = SGNSModel(vocab.size, embedding_dim=10)
    optimiser = AdaGrad(model)
    W_before = model.W.copy()
    batch_size = 32
    num_negatives = 2
    learning_rate = 0.1
    lr_floor = learning_rate * 1e-4
    total_steps_guess = max(200 * batch_size, 1)
    steps_done = 0
    global_step = 0
    while steps_done < 200:
        pairs = generate_pairs(token_ids, sampler, window_size=5)
        while steps_done < 200:
            batch = list(islice(pairs, batch_size))
            if not batch:
                break
            B = len(batch)
            center_batch = np.array([t[0] for t in batch], dtype=np.int32)
            context_batch = np.array([t[1] for t in batch], dtype=np.int32)
            neg_batch = sampler.sample_negatives_batch(center_batch, num_negatives)
            fwd = model.forward_batch(center_batch, context_batch, neg_batch)
            grads = compute_gradients_batch(fwd, num_negatives)
            progress = global_step / total_steps_guess
            lr = max(learning_rate * (1.0 - progress), lr_floor)
            optimiser.step(center_batch, context_batch, neg_batch, grads, lr)
            global_step += B
            steps_done += 1
    assert not np.allclose(model.W, W_before)
    assert float(np.abs(model.W).sum()) > 0.0


if __name__ == "__main__":
    tests = [
        test_loss_decreases_over_training,
        test_embeddings_change_after_training,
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
