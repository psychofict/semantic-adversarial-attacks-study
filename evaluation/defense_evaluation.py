#!/usr/bin/env python3
"""Defense effectiveness evaluation against adversarial attacks on multi-label
classifiers.

Evaluates:
  1. Adversarial training (standard and graph-aware).
  2. Input transformation defenses (JPEG compression, spatial smoothing,
     bit-depth reduction).
  3. Defense success vs clean-mAP tradeoff.
  4. Comparison of defense performance against semantic vs standard attacks.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import io
import os
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from torchvision import transforms
from tqdm import tqdm

from evaluation.attack_effectiveness import (
    compute_multilabel_metrics,
    fgsm_attack,
    load_multilabel_model,
    pgd_attack,
    semantic_aware_attack,
)

# ---------------------------------------------------------------------------
# Input-transformation defenses
# ---------------------------------------------------------------------------


def jpeg_compression_defense(
    images: torch.Tensor, quality: int = 75
) -> torch.Tensor:
    """Apply JPEG compression / decompression to a batch of images.

    Args:
        images:  (B, C, H, W) tensor in [0, 1].
        quality: JPEG quality factor (1--100).

    Returns:
        Reconstructed images tensor of the same shape.
    """
    device = images.device
    out = torch.zeros_like(images)
    to_pil = transforms.ToPILImage()
    to_tensor = transforms.ToTensor()

    for i in range(images.size(0)):
        pil_img = to_pil(images[i].cpu())
        buf = io.BytesIO()
        pil_img.save(buf, format="JPEG", quality=quality)
        buf.seek(0)
        pil_img = Image.open(buf)
        out[i] = to_tensor(pil_img).to(device)
    return out


def spatial_smoothing_defense(
    images: torch.Tensor, kernel_size: int = 3
) -> torch.Tensor:
    """Apply uniform spatial smoothing (box blur) to a batch of images.

    Args:
        images:      (B, C, H, W) tensor.
        kernel_size: size of the averaging kernel (must be odd).

    Returns:
        Smoothed images tensor.
    """
    padding = kernel_size // 2
    kernel = torch.ones(1, 1, kernel_size, kernel_size, device=images.device)
    kernel = kernel / kernel.numel()
    channels = images.size(1)
    # Depthwise convolution across channels
    kernel = kernel.repeat(channels, 1, 1, 1)
    smoothed = F.conv2d(images, kernel, padding=padding, groups=channels)
    return smoothed.clamp(0.0, 1.0)


def bit_depth_reduction_defense(
    images: torch.Tensor, bits: int = 4
) -> torch.Tensor:
    """Reduce bit depth of images to *bits* bits.

    Args:
        images: (B, C, H, W) tensor in [0, 1].
        bits:   target bit depth.

    Returns:
        Quantised images tensor.
    """
    levels = 2 ** bits - 1
    quantised = torch.round(images * levels) / levels
    return quantised.clamp(0.0, 1.0)


DEFENSE_REGISTRY: Dict[str, Callable] = {
    "jpeg": jpeg_compression_defense,
    "smoothing": spatial_smoothing_defense,
    "bit_reduction": bit_depth_reduction_defense,
    "none": lambda x: x,
}

# ---------------------------------------------------------------------------
# Adversarial training helpers
# ---------------------------------------------------------------------------


def adversarial_training_step(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epsilon: float = 8 / 255,
    attack_type: str = "pgd",
    num_steps: int = 7,
    cooccurrence: Optional[torch.Tensor] = None,
) -> float:
    """Perform one adversarial training step.

    Generates adversarial examples on the fly and trains on them.

    Returns:
        Scalar loss value.
    """
    model.eval()
    if attack_type == "pgd":
        adv_images = pgd_attack(model, images, labels, epsilon, criterion,
                                num_steps=num_steps)
    elif attack_type == "semantic" and cooccurrence is not None:
        adv_images = semantic_aware_attack(
            model, images, labels, epsilon, criterion,
            cooccurrence_matrix=cooccurrence, num_steps=num_steps,
        )
    else:
        adv_images = fgsm_attack(model, images, labels, epsilon, criterion)

    model.train()
    optimizer.zero_grad()
    logits = model(adv_images)
    loss = criterion(logits, labels)
    loss.backward()
    optimizer.step()
    return loss.item()


# ---------------------------------------------------------------------------
# Evaluation under defense
# ---------------------------------------------------------------------------


def evaluate_with_defense(
    model: nn.Module,
    dataloader: DataLoader,
    defense_fn: Callable[[torch.Tensor], torch.Tensor],
    device: torch.device,
    attack_fn: Optional[Callable] = None,
    epsilon: float = 8 / 255,
) -> Dict[str, float]:
    """Evaluate model accuracy when a defense is applied to inputs.

    If *attack_fn* is None, evaluates clean accuracy through the defense.
    Otherwise, first attacks, then defends, then evaluates.

    Returns:
        Dictionary with 'mAP', 'precision', 'recall'.
    """
    criterion = nn.BCEWithLogitsLoss()
    all_scores: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    model.eval()
    for images, labels in tqdm(dataloader, desc="Defense eval"):
        images = images.to(device)
        labels = labels.to(device).float()

        if attack_fn is not None:
            images = attack_fn(model, images, labels, epsilon, criterion)

        # Apply defense transformation
        images = defense_fn(images)

        with torch.no_grad():
            logits = model(images)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_scores.append(probs)
        all_labels.append(labels.cpu().numpy())

    scores = np.concatenate(all_scores, axis=0)
    gt = np.concatenate(all_labels, axis=0)
    return compute_multilabel_metrics(scores, gt)


# ---------------------------------------------------------------------------
# Visualization: defense tradeoff plot
# ---------------------------------------------------------------------------


def plot_defense_tradeoff(
    results: Dict[str, Dict[str, float]],
    output_path: str,
) -> None:
    """Plot clean-mAP vs adversarial-mAP tradeoff for each defense.

    Args:
        results: defense_name -> {'clean_mAP': ..., 'adv_mAP_pgd': ...,
                 'adv_mAP_semantic': ...}.
        output_path: path for the saved figure.
    """
    defense_names = list(results.keys())
    clean_maps = [results[d]["clean_mAP"] for d in defense_names]
    adv_pgd = [results[d].get("adv_mAP_pgd", 0) for d in defense_names]
    adv_sem = [results[d].get("adv_mAP_semantic", 0) for d in defense_names]

    x = np.arange(len(defense_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width, clean_maps, width, label="Clean", color="#4c72b0")
    ax.bar(x, adv_pgd, width, label="Under PGD", color="#dd8452")
    ax.bar(x + width, adv_sem, width, label="Under Semantic", color="#c44e52")

    ax.set_xticks(x)
    ax.set_xticklabels(defense_names, fontsize=9)
    ax.set_ylabel("mAP", fontsize=11)
    ax.set_title("Defense Effectiveness: Clean vs Adversarial mAP", fontsize=13)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.0)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Defense tradeoff plot saved to {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate defense strategies against multi-label adversarial attacks."
    )
    parser.add_argument("--model", type=str, default="resnet101")
    parser.add_argument("--dataset", type=str, default="voc",
                        choices=["voc", "coco"])
    parser.add_argument("--defense_type", type=str, default="jpeg",
                        choices=list(DEFENSE_REGISTRY.keys()) + ["adversarial_training"],
                        help="Defense to evaluate.")
    parser.add_argument("--epsilon", type=float, default=8 / 255)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="results/figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 20 if args.dataset == "voc" else 80

    print(f"[INFO] Model={args.model}, Defense={args.defense_type}, "
          f"eps={args.epsilon:.4f}")

    model = load_multilabel_model(args.model, num_classes, device)

    if args.defense_type == "adversarial_training":
        print("[INFO] Adversarial training requires a training DataLoader. "
              "Use adversarial_training_step() inside your training loop.")
    else:
        defense_fn = DEFENSE_REGISTRY[args.defense_type]
        print(f"[INFO] Defense function '{args.defense_type}' loaded.")
        print("[WARN] No dataloader configured -- plug in your own DataLoader "
              "and call evaluate_with_defense().")


if __name__ == "__main__":
    main()
