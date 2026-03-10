#!/usr/bin/env python3
"""Cross-model adversarial transferability study.

Generates adversarial examples on a *source* multi-label classifier and
evaluates them on one or more *target* classifiers.  Builds a transfer-rate
matrix and compares standard (PGD) vs semantic-aware transferability.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from evaluation.attack_effectiveness import (
    fgsm_attack,
    load_multilabel_model,
    pgd_attack,
    semantic_aware_attack,
)

# ---------------------------------------------------------------------------
# Transfer evaluation helpers
# ---------------------------------------------------------------------------


def generate_adversarial_batch(
    source_model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    attack_type: str,
    epsilon: float,
    criterion: nn.Module,
    num_steps: int = 20,
    cooccurrence: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Generate a batch of adversarial examples using the source model.

    Args:
        source_model: model used to craft perturbations.
        images:       (B, C, H, W) clean images.
        labels:       (B, num_classes) binary labels.
        attack_type:  'fgsm', 'pgd', or 'semantic'.
        epsilon:      perturbation budget.
        criterion:    loss function.
        num_steps:    iterations for iterative attacks.
        cooccurrence: (C, C) co-occurrence matrix (needed for semantic).

    Returns:
        Adversarial images tensor of same shape as *images*.
    """
    if attack_type == "fgsm":
        return fgsm_attack(source_model, images, labels, epsilon, criterion)
    elif attack_type == "pgd":
        return pgd_attack(source_model, images, labels, epsilon, criterion,
                          num_steps=num_steps)
    elif attack_type == "semantic":
        if cooccurrence is None:
            raise ValueError("Semantic attack requires a cooccurrence matrix.")
        return semantic_aware_attack(
            source_model, images, labels, epsilon, criterion,
            cooccurrence_matrix=cooccurrence, num_steps=num_steps,
        )
    else:
        raise ValueError(f"Unknown attack type: {attack_type}")


def evaluate_on_target(
    target_model: nn.Module,
    adv_images: torch.Tensor,
    labels: torch.Tensor,
    threshold: float = 0.5,
) -> Tuple[float, float]:
    """Evaluate adversarial images on the target model.

    Returns:
        (mAP, attack_success_rate) tuple.
    """
    target_model.eval()
    with torch.no_grad():
        logits = target_model(adv_images)
    probs = torch.sigmoid(logits).cpu().numpy()
    gt = labels.cpu().numpy()

    # mAP
    aps = []
    for c in range(gt.shape[1]):
        if gt[:, c].sum() > 0:
            aps.append(average_precision_score(gt[:, c], probs[:, c]))
    mean_ap = float(np.mean(aps)) if aps else 0.0

    # Attack success rate (fraction of positive labels flipped)
    preds = (probs >= threshold).astype(np.float32)
    positives = gt == 1
    flipped = (preds[positives] != gt[positives]).sum()
    asr = float(flipped) / (positives.sum() + 1e-8)

    return mean_ap, asr


# ---------------------------------------------------------------------------
# Full transfer study
# ---------------------------------------------------------------------------


def run_transfer_study(
    source_model: nn.Module,
    target_models: Dict[str, nn.Module],
    dataloader: DataLoader,
    attack_type: str,
    epsilon: float,
    device: torch.device,
    num_steps: int = 20,
    cooccurrence: Optional[torch.Tensor] = None,
) -> Dict[str, Dict[str, float]]:
    """Run a full transferability study.

    Args:
        source_model:  model used to generate adversarial examples.
        target_models: {name: model} dict of target models.
        dataloader:    provides (images, labels) batches.
        attack_type:   'fgsm', 'pgd', or 'semantic'.
        epsilon:       perturbation budget.
        device:        torch device.
        num_steps:     PGD / semantic steps.
        cooccurrence:  label co-occurrence matrix.

    Returns:
        Nested dict: target_name -> {'mAP': ..., 'asr': ...}.
    """
    criterion = nn.BCEWithLogitsLoss()
    accumulators: Dict[str, List[Tuple[float, float]]] = {
        name: [] for name in target_models
    }

    source_model.eval()
    for images, labels in tqdm(dataloader, desc="Transfer study"):
        images = images.to(device)
        labels = labels.to(device).float()

        adv_images = generate_adversarial_batch(
            source_model, images, labels, attack_type, epsilon,
            criterion, num_steps=num_steps, cooccurrence=cooccurrence,
        )

        for name, tgt_model in target_models.items():
            tgt_model.eval()
            m_ap, asr = evaluate_on_target(tgt_model, adv_images, labels)
            accumulators[name].append((m_ap, asr))

    results: Dict[str, Dict[str, float]] = {}
    for name, vals in accumulators.items():
        maps, asrs = zip(*vals)
        results[name] = {
            "mAP": float(np.mean(maps)),
            "asr": float(np.mean(asrs)),
        }
    return results


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------


def plot_transfer_matrix(
    matrix: np.ndarray,
    model_names: List[str],
    output_path: str,
    metric_label: str = "Transfer ASR (%)",
) -> None:
    """Plot a heatmap of the cross-model transfer matrix.

    Args:
        matrix:       (M, M) transfer metric values; diagonal is NaN.
        model_names:  list of model name strings.
        output_path:  file path for the saved figure.
        metric_label: colour-bar label.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        matrix * 100,
        xticklabels=model_names,
        yticklabels=model_names,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        linewidths=0.5,
        ax=ax,
        mask=np.isnan(matrix),
    )
    ax.set_xlabel("Target model", fontsize=11)
    ax.set_ylabel("Source model", fontsize=11)
    ax.set_title(f"Cross-Model Transfer Matrix  ({metric_label})", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[INFO] Transfer matrix saved to {output_path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Adversarial transferability across multi-label classifiers."
    )
    parser.add_argument("--source_model", type=str, default="resnet101")
    parser.add_argument("--target_models", type=str, nargs="+",
                        default=["resnet50"],
                        help="Target model names.")
    parser.add_argument("--attack_type", type=str, default="pgd",
                        choices=["fgsm", "pgd", "semantic"])
    parser.add_argument("--epsilon", type=float, default=8 / 255)
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--dataset", type=str, default="voc",
                        choices=["voc", "coco"])
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--output_dir", type=str, default="results/figures")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 20 if args.dataset == "voc" else 80

    print(f"[INFO] Source={args.source_model}, Targets={args.target_models}")
    print(f"[INFO] Attack={args.attack_type}, eps={args.epsilon:.4f}")

    src_model = load_multilabel_model(args.source_model, num_classes, device)
    tgt_models = {
        name: load_multilabel_model(name, num_classes, device)
        for name in args.target_models
    }

    print("[WARN] No dataloader configured -- plug in your own DataLoader.")
    print("[INFO] Transfer study pipeline ready.  Call run_transfer_study() "
          "with a populated DataLoader.")


if __name__ == "__main__":
    main()
