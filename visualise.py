# WHY THIS FILE EXISTS: Turns learned embeddings into a 2D PCA scatter plot for
#   qualitative inspection — relational geometry (e.g. country–capital directions)
#   is easier to communicate visually than tables of cosine similarities.
# MATHEMATICAL OBJECT: Uses evaluation.pca_2d — truncated SVD of centred rows of W.
# KEY DESIGN DECISION: Only words requested (seed + comparison endpoints) are
#   projected, so the PCA basis fits the displayed subset rather than the full V×d.
# NUMERICAL RISK: None beyond pca_2d; missing words are skipped so plotting never
#   crashes on OOV endpoints.

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluation import pca_2d
from model import SGNSModel
from vocabulary import Vocabulary


def plot_embeddings_pca(
    model: SGNSModel,
    vocab: Vocabulary,
    output_path: str,
    *,
    seed_words: list[str],
    comparison_pairs: list[tuple[str, str]] | None = None,
) -> None:
    pairs = comparison_pairs if comparison_pairs is not None else []
    extra: list[str] = []
    for w1, w2 in pairs:
        extra.append(w1)
        extra.append(w2)

    seen: set[str] = set()
    word_list: list[str] = []
    for w in seed_words + extra:
        if w in seen:
            continue
        seen.add(w)
        if vocab.lookup(w) is None:
            continue
        word_list.append(w)

    if not word_list:
        print("PCA plot skipped — no requested words in vocabulary")
        return

    coords, labels = pca_2d(model, vocab, words=word_list)
    n: int = coords.shape[0]
    label_to_xy: dict[str, tuple[float, float]] = {
        labels[i]: (float(coords[i, 0]), float(coords[i, 1])) for i in range(n)
    }

    seed_set = {w for w in seed_words if w in label_to_xy}
    comparison_only = {w for w in label_to_xy if w not in seed_set}

    fig, ax = plt.subplots(figsize=(12, 8))
    ax.set_facecolor("white")
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.grid(False)

    color_seed = "#2563eb"
    color_cmp = "#dc2626"

    for w in sorted(seed_set):
        x, y = label_to_xy[w]
        ax.scatter([x], [y], s=60, c=color_seed, zorder=3)
        ax.annotate(w, xy=(x, y), xytext=(x + 0.02, y + 0.02), fontsize=9)

    for w in sorted(comparison_only):
        x, y = label_to_xy[w]
        ax.scatter([x], [y], s=60, c=color_cmp, zorder=3)
        ax.annotate(w, xy=(x, y), xytext=(x + 0.02, y + 0.02), fontsize=9)

    for w1, w2 in pairs:
        if w1 not in label_to_xy or w2 not in label_to_xy:
            continue
        x1, y1 = label_to_xy[w1]
        x2, y2 = label_to_xy[w2]
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>",
                color="#64748b",
                lw=0.8,
                shrinkA=4,
                shrinkB=4,
            ),
            zorder=2,
        )

    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"PCA plot saved → {output_path}")
