#!/usr/bin/env python3
"""Publication-quality label dependency graph visualisation.

Creates a NetworkX directed graph where:
  - Node size encodes label frequency.
  - Edge width / opacity encodes co-occurrence strength.
  - Colour highlights the most vulnerable label pairs (red).
  - Spring layout for natural clustering.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def build_label_graph(
    label_names: List[str],
    cond_prob: np.ndarray,
    label_freq: np.ndarray,
    edge_threshold: float = 0.15,
) -> nx.DiGraph:
    """Build a directed graph from conditional probability matrix.

    Args:
        label_names:    class name strings.
        cond_prob:      (C, C) matrix of P(col | row).
        label_freq:     (C,) absolute or relative frequency of each label.
        edge_threshold: minimum P(j|i) to include edge i -> j.

    Returns:
        NetworkX DiGraph with 'freq' node attribute and 'weight' edge
        attribute.
    """
    G = nx.DiGraph()
    for idx, name in enumerate(label_names):
        G.add_node(name, freq=float(label_freq[idx]))

    n = len(label_names)
    for i in range(n):
        for j in range(n):
            if i != j and cond_prob[i, j] >= edge_threshold:
                G.add_edge(
                    label_names[i],
                    label_names[j],
                    weight=float(cond_prob[i, j]),
                )
    return G


# ---------------------------------------------------------------------------
# Vulnerable-pair detection
# ---------------------------------------------------------------------------


def identify_vulnerable_pairs(
    cond_prob: np.ndarray,
    label_names: List[str],
    top_k: int = 10,
) -> Set[Tuple[str, str]]:
    """Return the top-k most vulnerable directed label pairs.

    Vulnerability is approximated by the product
    P(j|i) * P(i|j), capturing mutual dependence.
    """
    n = len(label_names)
    scores: List[Tuple[str, str, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            mutual = cond_prob[i, j] * cond_prob[j, i]
            scores.append((label_names[i], label_names[j], mutual))
    scores.sort(key=lambda t: t[2], reverse=True)
    pairs: Set[Tuple[str, str]] = set()
    for a, b, _ in scores[:top_k]:
        pairs.add((a, b))
        pairs.add((b, a))
    return pairs


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------


def draw_label_dependency_graph(
    G: nx.DiGraph,
    vulnerable_pairs: Set[Tuple[str, str]],
    output_path: str,
    title: str = "Label Dependency Graph",
    figsize: Tuple[int, int] = (14, 11),
) -> None:
    """Render and save the label dependency graph.

    - Node size proportional to label frequency.
    - Vulnerable edges drawn in red; others in grey-blue.
    - Spring layout with fixed seed for reproducibility.
    """
    pos = nx.spring_layout(G, k=2.0, seed=42, iterations=120)

    # Node sizes: scale frequency to point sizes
    freqs = np.array([G.nodes[n].get("freq", 1.0) for n in G.nodes()])
    max_freq = freqs.max() if freqs.max() > 0 else 1.0
    node_sizes = 300 + 2000 * (freqs / max_freq)

    # Edge partitioning
    vuln_edges = [(u, v) for u, v in G.edges() if (u, v) in vulnerable_pairs]
    safe_edges = [(u, v) for u, v in G.edges() if (u, v) not in vulnerable_pairs]

    vuln_weights = [G[u][v]["weight"] for u, v in vuln_edges]
    safe_weights = [G[u][v]["weight"] for u, v in safe_edges]

    fig, ax = plt.subplots(figsize=figsize)

    # Draw safe edges
    if safe_edges:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=safe_edges,
            width=[w * 2.5 for w in safe_weights],
            alpha=0.35,
            edge_color="#6baed6",
            connectionstyle="arc3,rad=0.08",
            ax=ax,
        )

    # Draw vulnerable edges (highlighted)
    if vuln_edges:
        nx.draw_networkx_edges(
            G, pos,
            edgelist=vuln_edges,
            width=[w * 4.0 for w in vuln_weights],
            alpha=0.85,
            edge_color="#e41a1c",
            connectionstyle="arc3,rad=0.08",
            style="solid",
            ax=ax,
        )

    # Nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_size=node_sizes,
        node_color="#c6dbef",
        edgecolors="#2171b5",
        linewidths=1.5,
        ax=ax,
    )

    # Labels
    nx.draw_networkx_labels(
        G, pos,
        font_size=8,
        font_weight="bold",
        font_color="#333333",
        ax=ax,
    )

    # Legend proxy artists
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], color="#6baed6", linewidth=2, label="Normal edge"),
        Line2D([0], [0], color="#e41a1c", linewidth=3, label="Vulnerable pair"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#c6dbef",
               markersize=12, markeredgecolor="#2171b5", label="Label node"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=9,
              framealpha=0.9)

    ax.set_title(title, fontsize=15, pad=14)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Label dependency graph saved to {output_path}")


# ---------------------------------------------------------------------------
# Demo with synthetic data
# ---------------------------------------------------------------------------


def demo_voc_graph(output_dir: str) -> None:
    """Generate a demo graph using synthetic VOC-like statistics."""
    label_names = [
        "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
        "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
        "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
    ]
    rng = np.random.RandomState(2024)
    n = len(label_names)
    # Synthetic conditional probabilities with known strong pairs
    cond_prob = rng.uniform(0.02, 0.15, size=(n, n))
    np.fill_diagonal(cond_prob, 1.0)
    # Inject strong co-occurrences
    strong = [(14, 1), (14, 6), (14, 13), (8, 10), (8, 17), (7, 11)]
    for i, j in strong:
        cond_prob[i, j] = rng.uniform(0.45, 0.75)
        cond_prob[j, i] = rng.uniform(0.30, 0.55)

    label_freq = rng.randint(50, 3000, size=n).astype(float)

    G = build_label_graph(label_names, cond_prob, label_freq, edge_threshold=0.20)
    vuln = identify_vulnerable_pairs(cond_prob, label_names, top_k=6)

    out_path = os.path.join(output_dir, "label_dependency_graph.png")
    draw_label_dependency_graph(G, vuln, out_path,
                                title="VOC 2012 Label Dependency Graph")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise multi-label dependency graph."
    )
    parser.add_argument("--output_dir", type=str, default="results/figures")
    parser.add_argument("--demo", action="store_true",
                        help="Generate a demo graph with synthetic VOC data.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.demo:
        demo_voc_graph(args.output_dir)
    else:
        print("[INFO] Provide --demo flag for synthetic example, or import "
              "build_label_graph / draw_label_dependency_graph in your own "
              "script.")


if __name__ == "__main__":
    main()
