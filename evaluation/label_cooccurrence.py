#!/usr/bin/env python3
"""Label co-occurrence study for multi-label datasets.

Builds co-occurrence matrices, computes conditional label probabilities,
identifies strongly correlated label pairs, and produces publication-quality
heatmap and graph visualizations.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn as sns
from scipy import stats

# ---------------------------------------------------------------------------
# Label lists
# ---------------------------------------------------------------------------

VOC_LABELS: List[str] = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

COCO_LABELS: List[str] = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
    "truck", "boat", "traffic light", "fire hydrant", "stop sign",
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag",
    "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite",
    "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon",
    "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot",
    "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant",
    "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote",
    "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush",
]


# ---------------------------------------------------------------------------
# Annotation loading
# ---------------------------------------------------------------------------

def load_voc_annotations(annotation_dir: str) -> Tuple[np.ndarray, List[str]]:
    """Parse PASCAL VOC XML annotation files and return a binary label matrix.

    Returns:
        labels_matrix: (N, C) binary matrix where N = number of images,
                       C = number of classes.
        label_names:   list of class name strings.
    """
    label_to_idx: Dict[str, int] = {l: i for i, l in enumerate(VOC_LABELS)}
    xml_files = sorted(Path(annotation_dir).glob("*.xml"))
    if not xml_files:
        raise FileNotFoundError(f"No XML files found in {annotation_dir}")

    matrix = np.zeros((len(xml_files), len(VOC_LABELS)), dtype=np.float32)
    for row, xml_path in enumerate(xml_files):
        tree = ET.parse(xml_path)
        for obj in tree.findall(".//object"):
            name = obj.findtext("name", "").strip()
            if name in label_to_idx:
                matrix[row, label_to_idx[name]] = 1.0
    return matrix, VOC_LABELS


def load_coco_annotations(annotation_path: str) -> Tuple[np.ndarray, List[str]]:
    """Parse MS-COCO JSON annotation file and return a binary label matrix.

    Returns:
        labels_matrix: (N, C) binary matrix.
        label_names:   list of class name strings.
    """
    with open(annotation_path, "r") as fh:
        data = json.load(fh)

    cat_id_to_name: Dict[int, str] = {
        c["id"]: c["name"] for c in data["categories"]
    }
    name_to_idx: Dict[str, int] = {n: i for i, n in enumerate(COCO_LABELS)}

    image_ids = sorted({img["id"] for img in data["images"]})
    imgid_to_row: Dict[int, int] = {iid: r for r, iid in enumerate(image_ids)}

    matrix = np.zeros((len(image_ids), len(COCO_LABELS)), dtype=np.float32)
    for ann in data["annotations"]:
        img_id = ann["image_id"]
        cat_name = cat_id_to_name.get(ann["category_id"], "")
        if img_id in imgid_to_row and cat_name in name_to_idx:
            matrix[imgid_to_row[img_id], name_to_idx[cat_name]] = 1.0
    return matrix, COCO_LABELS


# ---------------------------------------------------------------------------
# Co-occurrence computation
# ---------------------------------------------------------------------------

def build_cooccurrence_matrix(label_matrix: np.ndarray) -> np.ndarray:
    """Compute pairwise label co-occurrence counts.

    Args:
        label_matrix: (N, C) binary matrix.

    Returns:
        cooccur: (C, C) symmetric matrix where entry (i, j) counts the
                 number of images containing both label i and label j.
    """
    return label_matrix.T @ label_matrix


def compute_conditional_probabilities(
    cooccurrence: np.ndarray, label_counts: np.ndarray
) -> np.ndarray:
    """Compute P(label_j | label_i) for all pairs.

    Args:
        cooccurrence: (C, C) co-occurrence count matrix.
        label_counts: (C,) per-label frequency vector.

    Returns:
        cond_prob: (C, C) matrix where entry (i, j) = P(j | i).
    """
    counts = label_counts.copy()
    counts[counts == 0] = 1  # avoid division by zero
    return cooccurrence / counts[:, None]


def find_strong_correlations(
    cond_prob: np.ndarray,
    label_names: List[str],
    threshold: float = 0.3,
) -> List[Tuple[str, str, float]]:
    """Return label pairs whose conditional probability exceeds *threshold*.

    Only off-diagonal entries are considered.  Results are sorted in
    descending order of conditional probability.
    """
    n = cond_prob.shape[0]
    pairs: List[Tuple[str, str, float]] = []
    for i in range(n):
        for j in range(n):
            if i != j and cond_prob[i, j] >= threshold:
                pairs.append((label_names[i], label_names[j], float(cond_prob[i, j])))
    pairs.sort(key=lambda t: t[2], reverse=True)
    return pairs


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def plot_cooccurrence_heatmap(
    cond_prob: np.ndarray,
    label_names: List[str],
    output_path: str,
    title: str = "Label Conditional Probability  P(col | row)",
) -> None:
    """Save a seaborn heatmap of the conditional probability matrix."""
    n = len(label_names)
    figsize = (max(8, n * 0.45), max(6, n * 0.40))
    fig, ax = plt.subplots(figsize=figsize)
    sns.heatmap(
        cond_prob,
        xticklabels=label_names,
        yticklabels=label_names,
        cmap="YlOrRd",
        vmin=0.0,
        vmax=1.0,
        linewidths=0.3,
        annot=n <= 20,
        fmt=".2f" if n <= 20 else "",
        ax=ax,
    )
    ax.set_title(title, fontsize=13, pad=12)
    ax.set_xlabel("Target label  j", fontsize=11)
    ax.set_ylabel("Conditioning label  i", fontsize=11)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Heatmap saved to {output_path}")


def plot_cooccurrence_graph(
    cond_prob: np.ndarray,
    label_names: List[str],
    output_path: str,
    edge_threshold: float = 0.25,
) -> None:
    """Draw a NetworkX graph where edges represent strong co-occurrence."""
    G = nx.DiGraph()
    label_freq = np.diag(cond_prob)  # P(i|i) is always 1, use counts instead
    for idx, name in enumerate(label_names):
        G.add_node(name)

    for i in range(len(label_names)):
        for j in range(len(label_names)):
            if i != j and cond_prob[i, j] >= edge_threshold:
                G.add_edge(label_names[i], label_names[j], weight=cond_prob[i, j])

    if G.number_of_edges() == 0:
        print("[WARN] No edges above threshold; skipping graph plot.")
        return

    pos = nx.spring_layout(G, k=1.8, seed=42, iterations=80)
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]

    fig, ax = plt.subplots(figsize=(12, 10))
    nx.draw_networkx_nodes(G, pos, node_size=600, node_color="#6baed6", ax=ax)
    nx.draw_networkx_labels(G, pos, font_size=7, font_weight="bold", ax=ax)
    nx.draw_networkx_edges(
        G, pos,
        width=[w * 3 for w in edge_weights],
        alpha=0.6,
        edge_color=edge_weights,
        edge_cmap=plt.cm.Reds,
        connectionstyle="arc3,rad=0.1",
        ax=ax,
    )
    ax.set_title("Label Co-occurrence Graph", fontsize=14, pad=12)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Graph saved to {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse label co-occurrence in multi-label datasets."
    )
    parser.add_argument(
        "--dataset", type=str, default="voc", choices=["voc", "coco"],
        help="Dataset format to load (default: voc).",
    )
    parser.add_argument(
        "--annotation_path", type=str, required=True,
        help="Path to annotation directory (VOC) or JSON file (COCO).",
    )
    parser.add_argument(
        "--output_dir", type=str, default="results/figures",
        help="Directory to save output figures.",
    )
    parser.add_argument(
        "--threshold", type=float, default=0.3,
        help="Conditional-probability threshold for strong correlation.",
    )
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load annotations
    print(f"[INFO] Loading {args.dataset.upper()} annotations ...")
    if args.dataset == "voc":
        label_matrix, label_names = load_voc_annotations(args.annotation_path)
    else:
        label_matrix, label_names = load_coco_annotations(args.annotation_path)

    print(f"[INFO] Loaded {label_matrix.shape[0]} images, "
          f"{label_matrix.shape[1]} labels.")

    # Computation
    cooccur = build_cooccurrence_matrix(label_matrix)
    label_counts = label_matrix.sum(axis=0)
    cond_prob = compute_conditional_probabilities(cooccur, label_counts)

    strong_pairs = find_strong_correlations(cond_prob, label_names, args.threshold)
    print(f"\n[INFO] {len(strong_pairs)} strong label pairs "
          f"(P >= {args.threshold}):")
    for src, tgt, prob in strong_pairs[:20]:
        print(f"  P({tgt:>15s} | {src:<15s}) = {prob:.3f}")

    # Visualization
    heatmap_path = os.path.join(args.output_dir, "cooccurrence_heatmap.png")
    plot_cooccurrence_heatmap(cond_prob, label_names, heatmap_path)

    graph_path = os.path.join(args.output_dir, "cooccurrence_graph.png")
    plot_cooccurrence_graph(cond_prob, label_names, graph_path)

    print("\n[DONE] Co-occurrence evaluation complete.")


if __name__ == "__main__":
    main()
