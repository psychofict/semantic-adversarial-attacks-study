#!/usr/bin/env python3
"""Perturbation visualisation for adversarial multi-label attacks.

Produces side-by-side panels showing:
  1. Clean image
  2. Amplified perturbation (delta * scale)
  3. Adversarial image
for each attack type (FGSM, PGD, semantic-aware), and highlights which
spatial regions are most perturbed by the semantic attack.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from matplotlib.gridspec import GridSpec
from torchvision import transforms

from evaluation.attack_effectiveness import (
    fgsm_attack,
    load_multilabel_model,
    pgd_attack,
    semantic_aware_attack,
)

# ---------------------------------------------------------------------------
# Perturbation generation
# ---------------------------------------------------------------------------


def compute_perturbations(
    model: nn.Module,
    image: torch.Tensor,
    label: torch.Tensor,
    epsilon: float,
    criterion: nn.Module,
    cooccurrence: Optional[torch.Tensor] = None,
    num_steps: int = 20,
) -> Dict[str, torch.Tensor]:
    """Generate adversarial images for all attack types and return deltas.

    Args:
        model:        multi-label classifier.
        image:        (1, C, H, W) single image tensor.
        label:        (1, num_classes) binary label.
        epsilon:      perturbation budget.
        criterion:    loss function.
        cooccurrence: (num_classes, num_classes) co-occurrence matrix.
        num_steps:    steps for iterative attacks.

    Returns:
        dict mapping attack name to adversarial image tensor.
    """
    attacks: Dict[str, torch.Tensor] = {}

    attacks["fgsm"] = fgsm_attack(model, image, label, epsilon, criterion)
    attacks["pgd"] = pgd_attack(model, image, label, epsilon, criterion,
                                num_steps=num_steps)
    if cooccurrence is not None:
        attacks["semantic"] = semantic_aware_attack(
            model, image, label, epsilon, criterion,
            cooccurrence_matrix=cooccurrence, num_steps=num_steps,
        )
    return attacks


# ---------------------------------------------------------------------------
# Plotting helpers
# ---------------------------------------------------------------------------


def tensor_to_numpy_image(t: torch.Tensor) -> np.ndarray:
    """Convert (1, C, H, W) or (C, H, W) tensor to (H, W, C) numpy in [0, 1]."""
    if t.dim() == 4:
        t = t.squeeze(0)
    img = t.detach().cpu().permute(1, 2, 0).numpy()
    return np.clip(img, 0.0, 1.0)


def amplify_perturbation(
    delta: np.ndarray, scale: float = 10.0
) -> np.ndarray:
    """Scale and shift perturbation for visualisation.

    Maps delta values to [0, 1] range:  0.5 + delta * scale.
    """
    vis = 0.5 + delta * scale
    return np.clip(vis, 0.0, 1.0)


def plot_attack_comparison(
    clean_img: np.ndarray,
    adv_images: Dict[str, np.ndarray],
    output_path: str,
    amplification: float = 10.0,
    title: str = "Adversarial Perturbation Comparison",
) -> None:
    """Plot clean / perturbation / adversarial panels for each attack.

    Layout:
        Row per attack type.  Columns: clean | perturbation | adversarial.
    """
    attack_names = list(adv_images.keys())
    n_attacks = len(attack_names)

    fig = plt.figure(figsize=(12, 3.5 * n_attacks + 1))
    gs = GridSpec(n_attacks, 3, figure=fig, wspace=0.05, hspace=0.30)

    for row, name in enumerate(attack_names):
        adv = adv_images[name]
        delta = adv - clean_img
        pert_vis = amplify_perturbation(delta, scale=amplification)

        # Clean
        ax0 = fig.add_subplot(gs[row, 0])
        ax0.imshow(clean_img)
        ax0.set_title("Clean" if row == 0 else "", fontsize=10)
        ax0.set_ylabel(name.upper(), fontsize=11, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])

        # Perturbation
        ax1 = fig.add_subplot(gs[row, 1])
        ax1.imshow(pert_vis)
        ax1.set_title(f"Perturbation (x{amplification:.0f})" if row == 0 else "",
                       fontsize=10)
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Adversarial
        ax2 = fig.add_subplot(gs[row, 2])
        ax2.imshow(adv)
        ax2.set_title("Adversarial" if row == 0 else "", fontsize=10)
        ax2.set_xticks([])
        ax2.set_yticks([])

    fig.suptitle(title, fontsize=14, y=1.00)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Perturbation comparison saved to {output_path}")


def plot_perturbation_regions(
    clean_img: np.ndarray,
    adv_semantic: np.ndarray,
    output_path: str,
    percentile: float = 95.0,
) -> None:
    """Highlight spatial regions most affected by the semantic attack.

    Computes the L2 norm of the perturbation per pixel, thresholds at the
    given percentile, and overlays a red heat mask on the clean image.
    """
    delta = adv_semantic - clean_img
    delta_magnitude = np.linalg.norm(delta, axis=2)  # (H, W)

    threshold = np.percentile(delta_magnitude, percentile)
    mask = (delta_magnitude >= threshold).astype(np.float32)

    # Overlay
    overlay = clean_img.copy()
    overlay[:, :, 0] = np.clip(overlay[:, :, 0] + 0.5 * mask, 0, 1)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    axes[0].imshow(clean_img)
    axes[0].set_title("Clean image", fontsize=11)

    im = axes[1].imshow(delta_magnitude, cmap="hot")
    axes[1].set_title("Perturbation magnitude", fontsize=11)
    plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

    axes[2].imshow(overlay)
    axes[2].set_title(f"Highlighted regions (top {100 - percentile:.0f}%)", fontsize=11)

    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])

    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Perturbation regions saved to {output_path}")


# ---------------------------------------------------------------------------
# Demo with synthetic image
# ---------------------------------------------------------------------------


def demo(output_dir: str) -> None:
    """Generate a demo visualisation using a random synthetic image."""
    rng = np.random.RandomState(42)
    H, W = 224, 224

    # Synthetic clean image (random colourful patches)
    clean = rng.uniform(0.2, 0.8, size=(H, W, 3)).astype(np.float32)

    # Synthetic perturbations mimicking different attack characteristics
    fgsm_delta = 0.03 * np.sign(rng.randn(H, W, 3)).astype(np.float32)
    pgd_delta = 0.03 * np.clip(rng.randn(H, W, 3) * 0.8, -1, 1).astype(np.float32)
    # Semantic: concentrated in object-like regions (centre blob)
    yy, xx = np.mgrid[:H, :W]
    blob = np.exp(-((xx - W // 2) ** 2 + (yy - H // 2) ** 2) / (2 * 50 ** 2))
    sem_delta = 0.03 * np.sign(rng.randn(H, W, 3)).astype(np.float32)
    sem_delta *= blob[:, :, None]

    adv_images = {
        "fgsm": np.clip(clean + fgsm_delta, 0, 1),
        "pgd": np.clip(clean + pgd_delta, 0, 1),
        "semantic": np.clip(clean + sem_delta, 0, 1),
    }

    plot_attack_comparison(
        clean, adv_images,
        os.path.join(output_dir, "perturbation_comparison.png"),
        title="Adversarial Perturbation Comparison (Synthetic Demo)",
    )
    plot_perturbation_regions(
        clean, adv_images["semantic"],
        os.path.join(output_dir, "perturbation_regions.png"),
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualise adversarial perturbations on multi-label models."
    )
    parser.add_argument("--output_dir", type=str, default="results/figures")
    parser.add_argument("--demo", action="store_true",
                        help="Run synthetic demo visualisation.")
    parser.add_argument("--amplification", type=float, default=10.0,
                        help="Perturbation amplification factor for display.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    if args.demo:
        demo(args.output_dir)
    else:
        print("[INFO] Provide --demo for a synthetic example, or import "
              "plot_attack_comparison / plot_perturbation_regions in your "
              "own pipeline.")


if __name__ == "__main__":
    main()
