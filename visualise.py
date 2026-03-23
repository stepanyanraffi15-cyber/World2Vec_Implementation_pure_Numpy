# WHY THIS FILE EXISTS: Turns learned embeddings into 2D PCA plots for
#   qualitative inspection of semantic and relational geometry.
# THREE PLOTS:
#   plot_pca_query_neighbors  — query words + their nearest neighbours,
#                               colour-coded by query group.
#   plot_pca_relations        — parallel arrow plot proving analogical
#                               structure (king→queen ∥ man→woman).
#   plot_embeddings_pca       — legacy scatter with optional pair arrows
#                               (kept for backward compatibility).
# KEY DESIGN DECISION: PCA is always fit on only the displayed words,
#   not the full vocabulary — the projection then maximally separates
#   the concepts being studied.
# NUMERICAL RISK: None beyond evaluation helpers; OOV words are skipped.

from __future__ import annotations

import os
from typing import Literal

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from evaluation import (
    _normalise_rows,
    nearest_neighbours,
    pca_2d,
    pca_2d_with_explained_variance,
)
from model import SGNSModel
from vocabulary import Vocabulary

_GROUP_COLORS: tuple[str, ...] = (
    "#1d4ed8", "#b91c1c", "#047857", "#c2410c",
    "#7c3aed", "#0f766e", "#a21caf", "#b45309",
    "#0369a1", "#4d7c0f",
)

_OFFSET_DIRS: tuple[tuple[int, int], ...] = (
    (1, 1), (1, 0), (1, -1), (0, 1),
    (0, -1), (-1, 1), (-1, 0), (-1, -1),
)


def _label_offset(
    word: str, span_x: float, span_y: float
) -> tuple[float, float]:
    h = sum(ord(c) for c in word) % len(_OFFSET_DIRS)
    dx, dy = _OFFSET_DIRS[h]
    sx = 0.022 * max(float(span_x), 1e-9)
    sy = 0.022 * max(float(span_y), 1e-9)
    return dx * sx, dy * sy


def _nudge_overlaps(
    positions: dict[str, tuple[float, float]],
    *,
    min_dist_normalized: float,
    span_x: float,
    span_y: float,
) -> dict[str, tuple[float, float]]:
    sx = max(float(span_x), 1e-9)
    sy = max(float(span_y), 1e-9)
    out = dict(positions)
    words = sorted(out.keys())
    for _ in range(8):
        moved = False
        for i, wa in enumerate(words):
            xa, ya = out[wa]
            for wb in words[i + 1:]:
                xb, yb = out[wb]
                nx = (xa - xb) / sx
                ny = (ya - yb) / sy
                d = float(np.hypot(nx, ny))
                if d >= min_dist_normalized or d <= 0.0:
                    continue
                push = 0.5 * (min_dist_normalized - d) + 1e-9
                ux, uy = nx / d, ny / d
                out[wa] = (xa + push * ux * sx, ya + push * uy * sy)
                out[wb] = (xb - push * ux * sx, yb - push * uy * sy)
                xa, ya = out[wa]
                moved = True
        if not moved:
            break
    return out


def _make_axes(figsize: tuple[float, float]) -> tuple[plt.Figure, plt.Axes]:
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    ax.set_facecolor("white")
    ax.grid(False)
    for spine_name in ("bottom", "left"):
        ax.spines[spine_name].set_color("#cbd5e1")
        ax.spines[spine_name].set_linewidth(0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", which="both", length=0)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_xlabel("PC1", fontsize=11)
    ax.set_ylabel("PC2", fontsize=11)
    return fig, ax


def _save(fig: plt.Figure, path: str, dpi: int) -> None:
    out_dir = os.path.dirname(os.path.abspath(path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    plt.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _ev_text(ax: plt.Axes, ev: tuple[float, float]) -> None:
    ax.text(
        0.02, 0.02,
        f"Explained variance: PC1={ev[0]:.1%}, PC2={ev[1]:.1%}",
        transform=ax.transAxes,
        fontsize=8, color="#64748b", va="bottom", ha="left",
    )


def _neighbor_groups(
    query_words: list[str],
    vocab: Vocabulary,
    model: SGNSModel,
    *,
    top_k: int,
    W_norm: np.ndarray,
) -> list[tuple[str, list[tuple[str, float]]]]:
    groups: list[tuple[str, list[tuple[str, float]]]] = []
    for q in query_words:
        if vocab.lookup(q) is None:
            continue
        nbrs = nearest_neighbours(q, vocab, model, top_n=top_k, W_norm=W_norm)
        groups.append((q, nbrs))
    return groups


def _words_for_pca(
    groups: list[tuple[str, list[tuple[str, float]]]],
    *,
    mode: Literal["queries_only", "queries_and_neighbors"],
) -> list[str]:
    collected: list[str] = []
    seen: set[str] = set()
    for q, nbrs in groups:
        for w in (q,) if mode == "queries_only" else (q, *(n for n, _ in nbrs)):
            if w not in seen:
                seen.add(w)
                collected.append(w)
    return sorted(collected)


def _group_index_for_word(
    word: str,
    groups: list[tuple[str, list[tuple[str, float]]]],
    *,
    mode: Literal["queries_only", "queries_and_neighbors"],
) -> int:
    for gi, (q, nbrs) in enumerate(groups):
        if word == q:
            return gi
        if mode == "queries_and_neighbors":
            for nw, _ in nbrs:
                if nw == word:
                    return gi
    return -1


def plot_pca_query_neighbors(
    model: SGNSModel,
    vocab: Vocabulary,
    output_path: str,
    *,
    query_words: list[str],
    top_k: int = 8,
    mode: Literal["queries_only", "queries_and_neighbors"] = "queries_and_neighbors",
    annotate_similarity: bool = False,
    dpi: int = 200,
    figsize: tuple[float, float] = (12.0, 8.0),
) -> None:
    if top_k < 1:
        raise ValueError("top_k must be >= 1")
    W_norm = _normalise_rows(model.W)
    groups = _neighbor_groups(
        query_words, vocab, model, top_k=top_k, W_norm=W_norm
    )
    if not groups:
        print("PCA neighbor plot skipped — no valid query words in vocabulary")
        return

    word_list = _words_for_pca(groups, mode=mode)
    if not word_list:
        print("PCA neighbor plot skipped — no words to project")
        return

    coords, labels, ev = pca_2d_with_explained_variance(
        model, vocab, words=word_list
    )
    xy: dict[str, tuple[float, float]] = {
        labels[i]: (float(coords[i, 0]), float(coords[i, 1]))
        for i in range(len(labels))
    }

    xs = [xy[w][0] for w in word_list if w in xy]
    ys = [xy[w][1] for w in word_list if w in xy]
    span_x = float(max(xs) - min(xs)) if len(xs) > 1 else 1.0
    span_y = float(max(ys) - min(ys)) if len(ys) > 1 else 1.0

    text_positions: dict[str, tuple[float, float]] = {}
    for w in word_list:
        if w not in xy:
            continue
        px, py = xy[w]
        ox, oy = _label_offset(w, span_x, span_y)
        text_positions[w] = (px + ox, py + oy)
    text_positions = _nudge_overlaps(
        text_positions,
        min_dist_normalized=0.04,
        span_x=span_x,
        span_y=span_y,
    )

    fig, ax = _make_axes(figsize)
    if mode == "queries_only":
        ax.set_title("PCA projection of query words", fontsize=13, pad=12)
    else:
        ax.set_title(
            "PCA projection of query words and nearest neighbors",
            fontsize=13, pad=12,
        )

    query_set = {g[0] for g in groups}

    if mode == "queries_and_neighbors":
        for q, nbrs in groups:
            if q not in xy:
                continue
            x0, y0 = xy[q]
            for nw, _sim in nbrs:
                if nw not in xy or nw == q:
                    continue
                ax.annotate(
                    "",
                    xy=(xy[nw][0], xy[nw][1]),
                    xytext=(x0, y0),
                    arrowprops=dict(
                        arrowstyle="-|>", color="#94a3b8", lw=0.6,
                        alpha=0.65, shrinkA=6, shrinkB=6, mutation_scale=9,
                    ),
                    zorder=1,
                )

    for gi, (q, nbrs) in enumerate(groups):
        color = _GROUP_COLORS[gi % len(_GROUP_COLORS)]
        if q not in xy:
            continue
        qx, qy = xy[q]
        ax.scatter([qx], [qy], s=140, c=[color],
                   edgecolors="#0f172a", linewidths=0.9, zorder=4,
                   label=f"query: {q}")
        if mode == "queries_and_neighbors":
            n_x = [xy[nw][0] for nw, _ in nbrs if nw != q and nw in xy]
            n_y = [xy[nw][1] for nw, _ in nbrs if nw != q and nw in xy]
            if n_x:
                ax.scatter(n_x, n_y, s=38, c=[color],
                           alpha=0.55, edgecolors="none", zorder=3)

    for w in word_list:
        if w not in xy or w not in text_positions:
            continue
        gi = _group_index_for_word(w, groups, mode=mode)
        if gi < 0:
            continue
        px, py = xy[w]
        tx, ty = text_positions[w]
        fs = 10 if w in query_set else 8.5
        weight = "bold" if w in query_set else "normal"
        label_txt = w
        if (annotate_similarity and mode == "queries_and_neighbors"
                and w not in query_set):
            for q, nbrs in groups:
                for nw, sim in nbrs:
                    if nw == w:
                        label_txt = f"{w} ({sim:.2f})"
                        break
        ax.annotate(
            label_txt, xy=(px, py), xytext=(tx, ty),
            fontsize=fs, fontweight=weight, color="#0f172a",
            ha="center", va="center", zorder=5,
        )

    ax.legend(loc="upper right", frameon=True, fancybox=False,
              edgecolor="#e2e8f0", fontsize=9)
    _ev_text(ax, ev)
    ax.margins(0.14, 0.14)
    _save(fig, output_path, dpi)
    print(f"PCA neighbor plot saved → {output_path}")


def plot_pca_relations(
    model: SGNSModel,
    vocab: Vocabulary,
    output_path: str,
    *,
    relation_pairs: list[tuple[str, str]],
    analogy_groups: list[tuple[str, str, str, str]] | None = None,
    dpi: int = 200,
    figsize: tuple[float, float] = (12.0, 8.0),
) -> None:
    seen: set[str] = set()
    word_list: list[str] = []
    for a, b in relation_pairs:
        for w in (a, b):
            if w not in seen:
                seen.add(w)
                if vocab.lookup(w) is None:
                    print(f"  plot_pca_relations: '{w}' not in vocabulary, skipping")
                else:
                    word_list.append(w)
    if analogy_groups:
        for group in analogy_groups:
            for w in group:
                if w not in seen:
                    seen.add(w)
                    if vocab.lookup(w) is None:
                        print(f"  plot_pca_relations: '{w}' not in vocabulary, skipping")
                    else:
                        word_list.append(w)

    if len(word_list) < 3:
        print("PCA relations plot skipped — fewer than 3 valid words in vocabulary")
        return

    coords, labels, ev = pca_2d_with_explained_variance(
        model, vocab, words=sorted(word_list)
    )
    xy: dict[str, tuple[float, float]] = {
        labels[i]: (float(coords[i, 0]), float(coords[i, 1]))
        for i in range(len(labels))
    }

    xs = list(xy.values())
    span_x = float(max(v[0] for v in xs) - min(v[0] for v in xs)) if len(xs) > 1 else 1.0
    span_y = float(max(v[1] for v in xs) - min(v[1] for v in xs)) if len(xs) > 1 else 1.0

    word_color: dict[str, str] = {}
    pair_color: list[str] = []
    color_idx = 0
    for a, b in relation_pairs:
        c = _GROUP_COLORS[color_idx % len(_GROUP_COLORS)]
        pair_color.append(c)
        for w in (a, b):
            if w in xy and w not in word_color:
                word_color[w] = c
        color_idx += 1

    fig, ax = _make_axes(figsize)
    ax.set_title("Relational geometry of learned embeddings",
                 fontsize=13, pad=16)
    ax.text(
        0.5, 1.01,
        "Parallel arrows: strong for geographic & morphological pairs on text8; semantic pairs need larger corpora",
        transform=ax.transAxes, ha="center", fontsize=9, color="#64748b",
    )

    if analogy_groups:
        for gi, group in enumerate(analogy_groups):
            a, b, c, d = group
            if not all(w in xy for w in (a, b, c, d)):
                continue
            pts = np.array([xy[a], xy[b], xy[d], xy[c]])
            poly = plt.Polygon(
                pts, closed=True,
                facecolor=pair_color[gi % len(pair_color)],
                alpha=0.08, edgecolor="none", zorder=1,
            )
            ax.add_patch(poly)
            for p1, p2 in [(a, b), (c, d)]:
                ax.plot(
                    [xy[p1][0], xy[p2][0]],
                    [xy[p1][1], xy[p2][1]],
                    linestyle="--", linewidth=1.2, alpha=0.45,
                    color=pair_color[gi % len(pair_color)], zorder=2,
                )
            cx = float(np.mean([xy[w][0] for w in group]))
            cy = float(np.mean([xy[w][1] for w in group]))
            ax.text(
                cx, cy,
                f"{a}:{b} :: {c}:{d}",
                fontsize=7.5, color="#94a3b8", ha="center", va="center",
                zorder=3,
            )

    for (a, b), color in zip(relation_pairs, pair_color):
        if a not in xy or b not in xy:
            continue
        ax.annotate(
            "",
            xy=xy[b], xytext=xy[a],
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=1.8,
                mutation_scale=14, shrinkA=8, shrinkB=8,
            ),
            zorder=4,
        )

    for w, color in word_color.items():
        ax.scatter(
            [xy[w][0]], [xy[w][1]],
            s=120, c=[color],
            edgecolors="#0f172a", linewidths=0.8, zorder=5,
        )

    text_positions: dict[str, tuple[float, float]] = {}
    for w in xy:
        px, py = xy[w]
        ox, oy = _label_offset(w, span_x, span_y)
        text_positions[w] = (px + ox, py + oy)
    text_positions = _nudge_overlaps(
        text_positions,
        min_dist_normalized=0.05,
        span_x=span_x,
        span_y=span_y,
    )
    for w in xy:
        color = word_color.get(w, "#64748b")
        px, py = xy[w]
        tx, ty = text_positions[w]
        ax.annotate(
            w, xy=(px, py), xytext=(tx, ty),
            fontsize=10, color="#0f172a",
            ha="center", va="center", zorder=6,
        )

    _ev_text(ax, ev)
    ax.margins(0.2, 0.2)
    _save(fig, output_path, dpi)
    print(f"PCA relations plot saved → {output_path}")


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
