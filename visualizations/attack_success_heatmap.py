#!/usr/bin/env python3
"""Attack success heatmap: source label vs flipped label.

Creates a heatmap where rows represent source (positive) labels and columns
represent labels that were flipped by the adversarial attack.  Each cell
shows the rate at which the column label was flipped when the row label was
present.  This reveals which semantic transitions are easiest to attack.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------


def compute_flip_matrix(
    clean_preds: np.ndarray,
    adv_preds: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> np.ndarray:
    """Compute the source-label -> flipped-label rate matrix.

    For each pair (i, j):
      rate(i, j) = (# images where label i is positive AND label j was
                     correctly predicted on clean but flipped on adv)
                   / (# images where label i is positive AND label j was
                      correctly predicted on clean).

    Args:
        clean_preds: (N, C) clean prediction scores.
        adv_preds:   (N, C) adversarial prediction scores.
        labels:      (N, C) binary ground-truth.
        threshold:   decision boundary for predictions.

    Returns:
        (C, C) flip-rate matrix.
    """
    clean_bin = (clean_preds >= threshold).astype(np.float32)
    adv_bin = (adv_preds >= threshold).astype(np.float32)

    num_classes = labels.shape[1]
    flip_matrix = np.zeros((num_classes, num_classes), dtype=np.float64)

    for i in range(num_classes):
        # Images where label i is positive
        mask_i = labels[:, i] == 1
        if mask_i.sum() == 0:
            continue
        for j in range(num_classes):
            # Among those images, label j was correctly predicted on clean
            correct_j = clean_bin[mask_i, j] == labels[mask_i, j]
            # ... but flipped on adversarial
            flipped_j = adv_bin[mask_i, j] != labels[mask_i, j]
            joint = (correct_j & flipped_j).sum()
            denom = correct_j.sum()
            flip_matrix[i, j] = joint / (denom + 1e-8)

    return flip_matrix


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def plot_attack_success_heatmap(
    flip_matrix: np.ndarray,
    label_names: List[str],
    output_path: str,
    title: str = "Attack Success Heatmap: Source Label vs Flipped Label",
    figsize: Optional[Tuple[int, int]] = None,
) -> None:
    """Save a heatmap of the flip-rate matrix.

    Args:
        flip_matrix: (C, C) matrix of flip rates.
        label_names: class name strings.
        output_path: figure save path.
        title:       plot title.
        figsize:     matplotlib figure size.
    """
    n = len(label_names)
    if figsize is None:
        figsize = (max(9, n * 0.5), max(7, n * 0.45))

    fig, ax = plt.subplots(figsize=figsize)

    mask = np.eye(n, dtype=bool)  # mask diagonal (self-flip is trivial)
    sns.heatmap(
        flip_matrix * 100,
        xticklabels=label_names,
        yticklabels=label_names,
        mask=mask,
        cmap="YlOrRd",
        vmin=0,
        vmax=100,
        annot=n <= 20,
        fmt=".1f" if n <= 20 else "",
        linewidths=0.4,
        ax=ax,
        cbar_kws={"label": "Flip rate (%)"},
    )
    ax.set_xlabel("Flipped label", fontsize=11)
    ax.set_ylabel("Source (positive) label", fontsize=11)
    ax.set_title(title, fontsize=13, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Attack success heatmap saved to {output_path}")


def identify_most_vulnerable_transitions(
    flip_matrix: np.ndarray,
    label_names: List[str],
    top_k: int = 15,
) -> List[Tuple[str, str, float]]:
    """Return the top-k (source, flipped, rate) triples sorted by rate.

    Excludes diagonal entries.
    """
    n = len(label_names)
    entries: List[Tuple[str, str, float]] = []
    for i in range(n):
        for j in range(n):
            if i != j:
                entries.append((label_names[i], label_names[j], flip_matrix[i, j]))
    entries.sort(key=lambda t: t[2], reverse=True)
    return entries[:top_k]


# ---------------------------------------------------------------------------
# Demo with synthetic data
# ---------------------------------------------------------------------------


def demo(output_dir: str) -> None:
    """Generate a demo heatmap using synthetic VOC-like flip rates."""
    label_names = [
        "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
        "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
        "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
    ]
    rng = np.random.RandomState(2024)
    n = len(label_names)
    flip_matrix = rng.uniform(0.05, 0.25, size=(n, n))
    np.fill_diagonal(flip_matrix, 0.0)

    # Inject high-vulnerability transitions
    vulnerable = [
        (14, 1, 0.72), (14, 6, 0.68), (14, 13, 0.65),
        (8, 10, 0.61), (8, 17, 0.58), (7, 11, 0.70),
        (1, 14, 0.55), (6, 14, 0.52), (10, 8, 0.48),
    ]
    for i, j, v in vulnerable:
        flip_matrix[i, j] = v

    out_path = os.path.join(output_dir, "attack_success_heatmap.png")
    plot_attack_success_heatmap(flip_matrix, label_names, out_path)

    top = identify_most_vulnerable_transitions(flip_matrix, label_names, top_k=10)
    print("\n[INFO] Top vulnerable transitions:")
    for src, tgt, rate in top:
        print(f"  {src:>15s} -> {tgt:<15s}  flip rate = {rate * 100:.1f}%")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate attack success heatmap for multi-label attacks."
    )
    parser.add_argument("--output_dir", type=str, default="results/figures")
    parser.add_argument("--demo", action="store_true",
                        help="Generate synthetic demo heatmap.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.demo:
        demo(args.output_dir)
    else:
        print("[INFO] Use --demo for synthetic example, or call "
              "compute_flip_matrix() and plot_attack_success_heatmap() "
              "from your own evaluation pipeline.")


if __name__ == "__main__":
    main()
