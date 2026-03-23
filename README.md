<!-- After pushing to GitHub: replace stepanyanraffi15-cyber with your actual GitHub
     username in the badge URL and the git clone command. -->

# word2vec · pure NumPy

> Skip-Gram Word2Vec with Negative Sampling (SGNS) — no PyTorch, no TensorFlow.
> Every gradient hand-derived. Every numerical decision documented.

![tests](https://github.com/stepanyanraffi15-cyber/word2vec-numpy/actions/workflows/tests.yml/badge.svg)
![python](https://img.shields.io/badge/python-3.9%2B-blue)
![numpy only](https://img.shields.io/badge/numpy-only-orange)

## Results

### Nearest neighbours

Trained on text8 (17M tokens, 71k vocabulary). 3 epochs, SGD + linear LR decay.

| Query | Top neighbours (cosine similarity) |
|-------|-----------------------------------|
| `computer` | computers (0.887), graphics (0.873), hardware (0.871), computing (0.865) |
| `france` | spain (0.852), portugal (0.846), netherlands (0.838), belgium (0.822) |
| `university` | polytechnic (0.887), college (0.883), yale (0.867), harvard (0.862) |
| `music` | musical (0.900), folk (0.862), instrumental (0.859), jazz (0.843) |
| `war` | allied (0.787), wwii (0.782), guerrilla (0.781), stalingrad (0.775) |
| `king` | vii (0.880), pretender (0.855), prince (0.851), pippin (0.848) |

Loss is reported as the sum over 1 positive + k=10 negative terms per step (not per-sample average), so the theoretical floor is ~k·H(p) ≈ 2.5–3.0 at convergence.


### Analogies

| Query | 3CosAdd | 3CosMul |
|-------|---------|---------|
| king − man + woman | babies (0.727) | girls (1.131) |
| france − paris + london | edinburgh (0.728) | ithaca (1.046) |
| big − bigger + small | **smaller (0.873)** ✓ | **smaller (1.224)** ✓ |

> Morphological analogies resolve correctly. Semantic analogies (king/queen)
> require larger corpora — text8 is ~350× smaller than the Google News corpus
> used in the original paper.

### Optimiser comparison

| Optimiser | Final EMA loss | Speed | big→smaller | Notes |
|-----------|---------------|-------|-------------|-------|
| SGD + linear decay | **2.90** | 73,866 ex/s | ✓ | Default |
| AdaGrad | 3.09 | 37,391 ex/s | ✗ | `--adagrad` flag |

> AdaGrad's monotonically growing accumulators collapse the effective LR
> by epoch 2 on text8-scale data (100M steps). SGD with linear decay
> avoids this and produces better geometry. AdaGrad remains available
> via `--adagrad`; Adam or RMSProp would be the correct next step.

### Training curve

![Training loss curve](artifacts/loss_curve.png)

EMA loss from random baseline (7.62) to 2.90 over 100M training examples.

### Embedding geometry

**Nearest-neighbour clusters**

![PCA nearest-neighbour projection](artifacts/pca_neighbors.png)

> Semantic clusters are spatially separated: royalty (king/queen) bottom-centre,
> geography (france/paris/germany/berlin) top-right, gender (man/woman) top-left.
> PC1=37.1%, PC2=16.1% — 53% total in 2D from a 100-dim space.

**Relational geometry — parallel arrows**

![PCA relational geometry](artifacts/pca_relations.png)

> king→queen and man→woman point in approximately the same direction in embedding
> space. This parallelism is the geometric property underlying analogy arithmetic.
> The 3CosAdd failure (returning "babies" instead of "queen") is a corpus-size
> artefact — text8 at 17M tokens is ~350× smaller than the Google News corpus
> used in the original paper. The geometry is correct; the arithmetic is
> corpus-limited. 3CosMul partially compensates — see the Analogies table.

## What this implements

SGNS learns two embedding matrices — input **W** and output **W'** — by maximising the probability that real (centre, context) pairs score higher than noise pairs:

$$J = \sum_{(w,c) \in D} \left[ \log \sigma(\mathbf{u}_c \cdot \mathbf{v}_w) + \sum_{j=1}^{k} \mathbb{E}_{n_j \sim P_n} \log \sigma(-\mathbf{u}_{n_j} \cdot \mathbf{v}_w) \right]$$

- **v_w = W[w]** — input embedding for centre word *w*
- **u_c = W'[c]** — output embedding for context word *c*
- σ — logistic sigmoid
- *P_n(w) ∝ f(w)^{3/4}* — noise distribution
- *k* — number of negative samples per positive pair

At convergence the inner product approximates shifted PMI (Levy & Goldberg, 2014):

$$\mathbf{u}_c \cdot \mathbf{v}_w \approx \text{PMI}(w, c) - \log k$$

**W · W'^T ≈ M** where **M** is the shifted PMI matrix. Two separate matrices are needed: PMI is generally asymmetric under gradient dynamics and noise sampling, so factorising as W·W^T would impose an artificial symmetry constraint.

## Architecture

| File | Responsibility |
|------|---------------|
| `vocabulary.py` | Text → integer indices via regex tokeniser; frequency vector |
| `sampling.py` | Subsampling keep-probs; 100M-entry unigram table (O(1) draws) |
| `dataset.py` | Streaming `(center, context)` pairs; dynamic window w̃∼U(1,W) |
| `model.py` | W, W′ matrices; batched forward via einsum; logaddexp loss |
| `gradients.py` | Full SGNS gradient derivation; `np.add.at` batch update |
| `optimiser.py` | AdaGrad — h←h+g², update = −(lr/√h)·g |
| `trainer.py` | Epoch loop; mini-batch islice; linear LR decay; EMA loss |
| `evaluation.py` | Cosine neighbours; 3CosAdd; 3CosMul; SVD-PCA |
| `visualise.py` | PCA neighbours, relational arrows, legacy scatter |

### Two embedding matrices

**W** encodes "what kind of word is this?"; **W'** encodes "what kind of context is this?". Only **W** is used at evaluation — the output matrix absorbs frequency-related artefacts from the noise distribution. The PMI matrix is asymmetric under gradient dynamics, so two matrices avoid an artificial symmetry constraint.

### np.add.at — correctness, not just speed

When the same embedding row appears multiple times in one batch, `W[idx] -= lr * grad` buffers updates and applies only the last one. `np.add.at(W, idx, -lr * grad)` accumulates all updates. Concrete example: idx=[2,2,2] with gradients [1,1,1] — buffered `W[2] -= 1` gives −1; `np.add.at` gives −3 (correct).

### Linear LR decay

lr(t) = lr_0 · max(1 − t/T, 10^−4). Constant LR satisfies Σlr=∞ but not Σlr²<∞ — the parameter trajectory oscillates forever. Linear decay shrinks the oscillation ball, letting geometry converge.

## Quickstart

```bash
# Clone (Git LFS required for pretrained weights)
git clone https://github.com/stepanyanraffi15-cyber/word2vec-numpy
cd word2vec-numpy
git lfs pull          # downloads embeddings_final.npy (~27 MB)

# Install
pip install -r requirements.txt

# Run tests (6 test files, all should pass)
python -m pytest tests/ -v

# Download corpus
curl -O http://mattmahoney.net/dc/text8.zip && unzip text8.zip

# Train (SGD default — matches committed artifacts)
python main.py text8 --epochs 3 --output embeddings.npy

# Train with AdaGrad (slower, worse on text8 — see Results §Optimiser comparison)
python main.py text8 --adagrad --epochs 3 --output embeddings_adagrad.npy
```

| Parameter | Default | Rationale |
|-----------|---------|-----------|
| embedding_dim | 100 | Standard benchmark; sufficient for text8 |
| window_size | 5 | Balances syntactic and semantic similarity |
| num_negatives | 10 | Mikolov recommends 5–20 |
| learning_rate | 0.025 | Paper-standard; floor at lr×1e-4 |
| min_count | 5 | Removes ~60% hapax legomena |
| subsample_threshold | 1e-5 | "the" kept ~1.2% of the time |
| epochs | 3 | 1 epoch viable; 3 refines geometry |
| neg_table_size | 10^8 | Discretisation error < 10^-6 |

## Mathematical foundations

### Numerically stable sigmoid

The naive 1/(1 + exp(-x)) overflows for x ≪ 0 because exp(-x) → ∞. The implementation uses a piecewise formulation:
- x ≥ 0: 1 / (1 + exp(-x)) — exp(-x) ∈ (0, 1], safe
- x < 0: exp(x) / (1 + exp(x)) — exp(x) ∈ (0, 1), safe

### Analogy evaluation methods

Two ranking methods are implemented (Levy & Goldberg, 2014, §5):

**3CosAdd** (vector offset): \(w^* = \arg\max_w \cos(w,\; \hat b - \hat a + \hat c)\) where \(\hat\cdot\) denotes row-normalised embeddings. Fast and standard, but a high-norm \(\hat b\) can dominate the sum.

**3CosMul** (multiplicative): \(w^* = \arg\max_w \frac{s_b(w)\, s_c(w)}{s_a(w) + \varepsilon}\) with \(s_j(w) = (\cos(w,\hat j)+1)/2\) so factors lie in \([0,1]\). The floor \(\varepsilon\) avoids blow-ups when \(\cos(w,\hat a)\approx 0\). This treats the three cosine terms as separate evidence instead of a single vector sum.

Both are available as `evaluation.analogy` (3CosAdd) and `evaluation.analogy_mul` (3CosMul).

<details>
<summary>Full gradient derivation — click to expand</summary>

Starting from d/dx log σ(x) = 1 − σ(x) and d/dx log σ(−x) = −σ(x):

| Parameter | Gradient of Loss (−J) |
|-----------|----------------------|
| ∂L/∂v_c  | (σ(s₀)−1)·u_o + Σⱼ σ(sⱼ)·u_j |
| ∂L/∂u_o  | (σ(s₀)−1)·v_c |
| ∂L/∂u_j  | σ(sⱼ)·v_c |

Vectorised: labels y=[1,0,...,0], error e=σ(s)−y,
∂L/∂v_c = e⊤U, ∂L/∂U = e⊗v_c.

</details>

## Artifacts

Pretrained artifacts are committed to this repository.
Model weights use [Git LFS](https://git-lfs.github.com) —
run `git lfs pull` after cloning.

| File | Size | Description |
|------|------|-------------|
| `artifacts/pca_neighbors.png` | ~200 KB | PCA: query words + top-8 nearest neighbours, colour-coded by query |
| `artifacts/pca_relations.png` | ~200 KB | PCA: parallel arrows proving king→queen ∥ man→woman geometric structure |
| `artifacts/loss_curve.png` | ~150 KB | Training loss curve (viewable on GitHub) |
| `artifacts/results.md` | ~5 KB | Full nearest-neighbour and analogy output |
| `embeddings_final.npy` | ~27 MB | Trained W matrix, float32 (Git LFS) |
| `checkpoint_epoch{1,2,3}.npy` | ~27 MB each | Per-epoch snapshots (Git LFS) |

## Limitations & extensions

1. **Adam / AdaDelta** — AdaGrad is implemented in `optimiser.py`. Adam or AdaDelta would address AdaGrad's monotonically shrinking effective learning rate on very long runs.

2. **Hierarchical softmax** — An alternative to negative sampling that uses a binary tree over the vocabulary. Reduces the softmax from O(V) to O(log V) per step. Better for rare words but harder to implement and parallelize.

3. **Subword embeddings (FastText)** — Representing words as bags of character n-grams lets the model generalise to unseen words and morphological variants. "unhappiness" would share subword features with "happy", "unhappy", and "happiness".

4. **Multi-threaded training** — The original C implementation uses Hogwild! (lock-free parallel SGD). Each thread processes a different segment of the corpus, updating the shared embedding matrices without locks. Works because collisions on the same row are rare for large vocabularies.

5. **Evaluation on standard benchmarks** — WordSim-353, SimLex-999, and the Google analogy test set would give quantitative metrics instead of qualitative nearest-neighbour inspection.

6. **Adam / RMSProp** — AdaGrad's monotonically growing accumulators are a known limitation on long training runs. Adam with bias correction or RMSProp with LR reset would address this without losing the per-parameter adaptivity benefit.

7. **Larger corpus** — The king−man+woman analogy fails because text8 (17M tokens) is ~350× smaller than Google News (6B tokens). Nearest-neighbour geometry is sound; analogy arithmetic is corpus-limited.

## References

- Mikolov, T., Sutskever, I., Chen, K., Corrado, G., & Dean, J. (2013). *Distributed representations of words and phrases and their compositionality.* NeurIPS.
- Mikolov, T., Chen, K., Corrado, G., & Dean, J. (2013). *Efficient estimation of word representations in vector space.* ICLR Workshop.
- Levy, O., & Goldberg, Y. (2014). *Neural word embedding as implicit matrix factorization.* NeurIPS.
- Goldberg, Y., & Levy, O. (2014). *word2vec Explained: Deriving Mikolov et al.'s negative-sampling word-embedding method.* arXiv:1402.3722.
