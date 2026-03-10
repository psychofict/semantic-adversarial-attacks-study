#!/usr/bin/env python3
"""Confidence shift visualisations under adversarial attack.

Produces:
  1. Per-label before/after bar charts showing mean model confidence on
     clean vs adversarial inputs.
  2. Delta-confidence ranked list highlighting labels that flip with
     minimal perturbation.
  3. Per-image confidence waterfall for a selected sample.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------------------------
# Computation
# ---------------------------------------------------------------------------


def compute_mean_confidence(
    scores: np.ndarray,
    labels: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute mean model confidence on positive and negative ground-truth labels.

    Args:
        scores: (N, C) prediction probabilities.
        labels: (N, C) binary ground-truth.

    Returns:
        mean_pos_conf: (C,) mean confidence on positive labels per class.
        mean_neg_conf: (C,) mean confidence on negative labels per class.
    """
    num_classes = labels.shape[1]
    mean_pos = np.zeros(num_classes)
    mean_neg = np.zeros(num_classes)
    for c in range(num_classes):
        pos_mask = labels[:, c] == 1
        neg_mask = labels[:, c] == 0
        if pos_mask.sum() > 0:
            mean_pos[c] = scores[pos_mask, c].mean()
        if neg_mask.sum() > 0:
            mean_neg[c] = scores[neg_mask, c].mean()
    return mean_pos, mean_neg


def find_easy_flip_labels(
    clean_scores: np.ndarray,
    adv_scores: np.ndarray,
    labels: np.ndarray,
    label_names: List[str],
    threshold: float = 0.5,
    top_k: int = 10,
) -> List[Tuple[str, float, float, float]]:
    """Find labels that flip prediction with the smallest confidence change.

    A flip occurs when the clean prediction is correct but the adversarial
    prediction crosses the decision boundary.

    Returns:
        Sorted list of (label_name, clean_conf, adv_conf, delta) where
        delta = |clean_conf - threshold| -- smaller means easier to flip.
    """
    num_classes = labels.shape[1]
    results: List[Tuple[str, float, float, float]] = []

    for c in range(num_classes):
        pos_mask = labels[:, c] == 1
        if pos_mask.sum() == 0:
            continue
        clean_c = clean_scores[pos_mask, c]
        adv_c = adv_scores[pos_mask, c]

        # Correctly predicted on clean, flipped on adv
        correct = clean_c >= threshold
        flipped = adv_c < threshold
        both = correct & flipped

        if both.sum() == 0:
            continue

        avg_clean = clean_c[both].mean()
        avg_adv = adv_c[both].mean()
        margin = avg_clean - threshold  # how close to boundary on clean

        name = label_names[c] if c < len(label_names) else f"class_{c}"
        results.append((name, float(avg_clean), float(avg_adv), float(margin)))

    results.sort(key=lambda t: t[3])  # smallest margin = easiest flip
    return results[:top_k]


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def plot_confidence_bars(
    clean_pos_conf: np.ndarray,
    adv_pos_conf: np.ndarray,
    label_names: List[str],
    output_path: str,
    title: str = "Per-Label Confidence Shift Under Attack",
) -> None:
    """Side-by-side bar chart of clean vs adversarial confidence per label.

    Only the mean confidence on ground-truth positive samples is shown.
    """
    n = len(label_names)
    x = np.arange(n)
    width = 0.38

    fig, ax = plt.subplots(figsize=(max(10, n * 0.55), 5))
    bars_clean = ax.bar(x - width / 2, clean_pos_conf, width,
                        label="Clean", color="#4c72b0", edgecolor="white")
    bars_adv = ax.bar(x + width / 2, adv_pos_conf, width,
                      label="Adversarial", color="#c44e52", edgecolor="white")

    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, label="Threshold")
    ax.set_xticks(x)
    ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Mean confidence (positive GT)", fontsize=11)
    ax.set_ylim(0, 1.05)
    ax.set_title(title, fontsize=13, pad=10)
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confidence bar chart saved to {output_path}")


def plot_confidence_delta(
    clean_pos_conf: np.ndarray,
    adv_pos_conf: np.ndarray,
    label_names: List[str],
    output_path: str,
    title: str = "Confidence Drop Per Label",
) -> None:
    """Horizontal bar chart showing the confidence drop per label.

    Labels are sorted by the magnitude of the drop (largest drop at top).
    """
    delta = clean_pos_conf - adv_pos_conf
    order = np.argsort(delta)[::-1]
    sorted_names = [label_names[i] for i in order]
    sorted_delta = delta[order]

    colors = ["#c44e52" if d > 0.2 else "#dd8452" if d > 0.1 else "#4c72b0"
              for d in sorted_delta]

    fig, ax = plt.subplots(figsize=(8, max(5, len(label_names) * 0.3)))
    ax.barh(range(len(sorted_names)), sorted_delta, color=colors, edgecolor="white")
    ax.set_yticks(range(len(sorted_names)))
    ax.set_yticklabels(sorted_names, fontsize=8)
    ax.set_xlabel("Confidence drop", fontsize=11)
    ax.set_title(title, fontsize=13, pad=10)
    ax.invert_yaxis()
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Confidence delta chart saved to {output_path}")


def plot_single_image_waterfall(
    clean_scores: np.ndarray,
    adv_scores: np.ndarray,
    label_names: List[str],
    output_path: str,
    title: str = "Single-Image Confidence Waterfall",
) -> None:
    """Waterfall plot for a single image showing confidence before and after.

    Args:
        clean_scores: (C,) clean prediction probabilities for one image.
        adv_scores:   (C,) adversarial prediction probabilities for one image.
        label_names:  class name strings.
        output_path:  figure save path.
    """
    n = len(label_names)
    x = np.arange(n)

    fig, ax = plt.subplots(figsize=(max(10, n * 0.55), 5))
    ax.plot(x, clean_scores, "o-", color="#4c72b0", label="Clean", markersize=5)
    ax.plot(x, adv_scores, "s--", color="#c44e52", label="Adversarial", markersize=5)

    # Draw arrows for the biggest drops
    for i in range(n):
        delta = clean_scores[i] - adv_scores[i]
        if delta > 0.15:
            ax.annotate(
                "", xy=(i, adv_scores[i]), xytext=(i, clean_scores[i]),
                arrowprops=dict(arrowstyle="->", color="#e41a1c", lw=1.5),
            )

    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.8, alpha=0.7)
    ax.set_xticks(x)
    ax.set_xticklabels(label_names, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("Prediction confidence", fontsize=11)
    ax.set_ylim(-0.05, 1.05)
    ax.set_title(title, fontsize=13, pad=10)
    ax.legend(fontsize=9)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Waterfall plot saved to {output_path}")


# ---------------------------------------------------------------------------
# Demo with synthetic data
# ---------------------------------------------------------------------------


def demo(output_dir: str) -> None:
    """Generate demo plots using synthetic VOC-like confidence values."""
    label_names = [
        "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car",
        "cat", "chair", "cow", "diningtable", "dog", "horse", "motorbike",
        "person", "pottedplant", "sheep", "sofa", "train", "tvmonitor",
    ]
    rng = np.random.RandomState(2024)
    n = len(label_names)

    # Synthetic mean confidences on positive GT
    clean_conf = rng.uniform(0.60, 0.95, size=n)
    # Adversarial: drop varying amounts
    drops = rng.uniform(0.10, 0.50, size=n)
    adv_conf = np.clip(clean_conf - drops, 0.05, 0.95)

    plot_confidence_bars(
        clean_conf, adv_conf, label_names,
        os.path.join(output_dir, "confidence_shift_bars.png"),
    )
    plot_confidence_delta(
        clean_conf, adv_conf, label_names,
        os.path.join(output_dir, "confidence_delta.png"),
    )

    # Single-image waterfall
    single_clean = rng.uniform(0.55, 0.98, size=n)
    single_adv = np.clip(single_clean - rng.uniform(0.05, 0.55, size=n), 0.02, 0.97)
    plot_single_image_waterfall(
        single_clean, single_adv, label_names,
        os.path.join(output_dir, "confidence_waterfall.png"),
    )

    easy = find_easy_flip_labels(
        clean_conf.reshape(1, -1),
        adv_conf.reshape(1, -1),
        np.ones((1, n)),
        label_names,
    )
    print("\n[INFO] Labels that flip with minimal perturbation:")
    for name, cc, ac, margin in easy:
        print(f"  {name:>15s}  clean={cc:.3f}  adv={ac:.3f}  margin={margin:.3f}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise per-label confidence shifts under adversarial attack."
    )
    parser.add_argument("--output_dir", type=str, default="results/figures")
    parser.add_argument("--demo", action="store_true",
                        help="Generate demo plots with synthetic data.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.demo:
        demo(args.output_dir)
    else:
        print("[INFO] Use --demo for synthetic example, or call the plotting "
              "functions from your own evaluation pipeline.")


if __name__ == "__main__":
    main()
