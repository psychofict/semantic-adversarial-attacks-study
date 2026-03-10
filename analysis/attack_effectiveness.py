#!/usr/bin/env python3
"""Evaluate FGSM, PGD, and semantic-aware adversarial attacks on multi-label
classifiers.

Measures mAP, per-label precision / recall, targeted vs untargeted attack
success rate, and per-label-pair vulnerability.

Author: Ebenezer Tarubinga, Korea University
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, precision_score, recall_score
from torch.utils.data import DataLoader
from torchvision import models, transforms
from tqdm import tqdm

# ---------------------------------------------------------------------------
# Attack implementations
# ---------------------------------------------------------------------------


def fgsm_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    criterion: nn.Module,
) -> torch.Tensor:
    """Fast Gradient Sign Method for multi-label classification.

    Args:
        model:    multi-label classifier (outputs raw logits).
        images:   (B, C, H, W) batch of clean images.
        labels:   (B, num_classes) binary ground-truth labels.
        epsilon:  perturbation budget in [0, 1] scale.
        criterion: loss function (e.g. BCEWithLogitsLoss).

    Returns:
        Adversarial images clipped to [0, 1].
    """
    images_adv = images.clone().detach().requires_grad_(True)
    logits = model(images_adv)
    loss = criterion(logits, labels)
    loss.backward()

    perturbation = epsilon * images_adv.grad.sign()
    adv = (images + perturbation).clamp(0.0, 1.0)
    return adv.detach()


def pgd_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    criterion: nn.Module,
    num_steps: int = 20,
    step_size: Optional[float] = None,
    random_start: bool = True,
) -> torch.Tensor:
    """Projected Gradient Descent (PGD) attack for multi-label models.

    Args:
        model:        multi-label classifier.
        images:       clean images tensor.
        labels:       binary label tensor.
        epsilon:      L-inf perturbation budget.
        criterion:    loss function.
        num_steps:    number of PGD iterations.
        step_size:    per-step size (defaults to 2.5 * epsilon / num_steps).
        random_start: initialise inside the epsilon-ball.

    Returns:
        Adversarial images clipped to [0, 1].
    """
    if step_size is None:
        step_size = 2.5 * epsilon / num_steps

    adv = images.clone().detach()
    if random_start:
        adv = adv + torch.empty_like(adv).uniform_(-epsilon, epsilon)
        adv = adv.clamp(0.0, 1.0)

    for _ in range(num_steps):
        adv.requires_grad_(True)
        logits = model(adv)
        loss = criterion(logits, labels)
        loss.backward()
        grad_sign = adv.grad.detach().sign()
        adv = adv.detach() + step_size * grad_sign
        # Project back onto epsilon-ball around original images
        delta = torch.clamp(adv - images, -epsilon, epsilon)
        adv = (images + delta).clamp(0.0, 1.0)

    return adv.detach()


def semantic_aware_attack(
    model: nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    epsilon: float,
    criterion: nn.Module,
    cooccurrence_matrix: torch.Tensor,
    num_steps: int = 20,
    step_size: Optional[float] = None,
    alpha_semantic: float = 0.5,
) -> torch.Tensor:
    """Semantic-aware adversarial attack (Mahmood et al., CVPR 2024).

    Augments the standard PGD objective with a semantic term that
    encourages flipping co-occurring labels together.

    Args:
        model:                multi-label classifier.
        images:               clean images.
        labels:               binary labels.
        epsilon:              perturbation budget.
        criterion:            base loss (BCEWithLogitsLoss).
        cooccurrence_matrix:  (C, C) normalised co-occurrence weights.
        num_steps:            number of optimisation steps.
        step_size:            gradient step size.
        alpha_semantic:       weight of the semantic loss term.

    Returns:
        Adversarial images.
    """
    if step_size is None:
        step_size = 2.5 * epsilon / num_steps

    adv = images.clone().detach()
    adv = adv + torch.empty_like(adv).uniform_(-epsilon, epsilon)
    adv = adv.clamp(0.0, 1.0)

    for _ in range(num_steps):
        adv.requires_grad_(True)
        logits = model(adv)

        # Standard classification loss
        loss_cls = criterion(logits, labels)

        # Semantic loss: encourage co-occurring labels to flip together
        probs = torch.sigmoid(logits)
        # For positive labels, we want to push probability down
        # Weight the push by co-occurrence strength
        pos_mask = labels.float()
        semantic_weights = pos_mask @ cooccurrence_matrix  # (B, C)
        semantic_weights = semantic_weights / (semantic_weights.max(dim=1, keepdim=True)[0] + 1e-8)
        loss_semantic = (semantic_weights * probs * pos_mask).sum(dim=1).mean()

        loss = loss_cls + alpha_semantic * loss_semantic
        loss.backward()

        grad_sign = adv.grad.detach().sign()
        adv = adv.detach() + step_size * grad_sign
        delta = torch.clamp(adv - images, -epsilon, epsilon)
        adv = (images + delta).clamp(0.0, 1.0)

    return adv.detach()


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


def compute_multilabel_metrics(
    all_scores: np.ndarray,
    all_labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Compute mAP, macro-precision, and macro-recall.

    Args:
        all_scores: (N, C) prediction scores (sigmoid outputs).
        all_labels: (N, C) binary ground-truth labels.
        threshold:  decision threshold for precision/recall.

    Returns:
        Dictionary with 'mAP', 'precision', 'recall'.
    """
    # Per-class AP
    num_classes = all_labels.shape[1]
    aps: List[float] = []
    for c in range(num_classes):
        if all_labels[:, c].sum() > 0:
            aps.append(average_precision_score(all_labels[:, c], all_scores[:, c]))
    mean_ap = float(np.mean(aps)) if aps else 0.0

    preds_binary = (all_scores >= threshold).astype(np.float32)
    prec = float(precision_score(all_labels, preds_binary, average="macro", zero_division=0))
    rec = float(recall_score(all_labels, preds_binary, average="macro", zero_division=0))

    return {"mAP": mean_ap, "precision": prec, "recall": rec}


def per_label_metrics(
    all_scores: np.ndarray,
    all_labels: np.ndarray,
    label_names: List[str],
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Compute per-label AP, precision, and recall.

    Returns:
        Nested dict: label_name -> {'AP', 'precision', 'recall'}.
    """
    num_classes = all_labels.shape[1]
    results: Dict[str, Dict[str, float]] = {}
    preds_binary = (all_scores >= threshold).astype(np.float32)
    for c in range(num_classes):
        name = label_names[c] if c < len(label_names) else f"class_{c}"
        ap = (
            average_precision_score(all_labels[:, c], all_scores[:, c])
            if all_labels[:, c].sum() > 0
            else 0.0
        )
        prec = float(precision_score(all_labels[:, c], preds_binary[:, c], zero_division=0))
        rec = float(recall_score(all_labels[:, c], preds_binary[:, c], zero_division=0))
        results[name] = {"AP": ap, "precision": prec, "recall": rec}
    return results


def attack_success_rate(
    clean_preds: np.ndarray,
    adv_preds: np.ndarray,
    labels: np.ndarray,
) -> Dict[str, float]:
    """Compute overall and per-positive-label attack success rate.

    A label is "successfully attacked" if it was correctly predicted on the
    clean input but incorrectly predicted on the adversarial input.

    Returns:
        Dictionary with 'overall_asr' and 'per_label_asr' (average).
    """
    correct_clean = (clean_preds == labels).astype(np.float32)
    incorrect_adv = (adv_preds != labels).astype(np.float32)
    flipped = correct_clean * incorrect_adv

    # Only count labels that were correctly classified on clean input
    total_correct = correct_clean.sum()
    total_flipped = flipped.sum()
    overall = float(total_flipped / (total_correct + 1e-8))

    # Per-label average
    per_label_rates = []
    for c in range(labels.shape[1]):
        denom = correct_clean[:, c].sum()
        if denom > 0:
            per_label_rates.append(float(flipped[:, c].sum() / denom))
    avg_per_label = float(np.mean(per_label_rates)) if per_label_rates else 0.0

    return {"overall_asr": overall, "per_label_asr": avg_per_label}


def label_pair_vulnerability(
    clean_scores: np.ndarray,
    adv_scores: np.ndarray,
    labels: np.ndarray,
    label_names: List[str],
    threshold: float = 0.5,
    top_k: int = 20,
) -> List[Tuple[str, str, float]]:
    """Identify the most vulnerable label pairs under attack.

    For every pair (i, j) where both labels are positive, measure how often
    both are simultaneously flipped by the attack.

    Returns:
        Sorted list of (label_i, label_j, joint_flip_rate).
    """
    clean_preds = (clean_scores >= threshold).astype(np.float32)
    adv_preds = (adv_scores >= threshold).astype(np.float32)
    num_classes = labels.shape[1]

    pair_rates: List[Tuple[str, str, float]] = []
    for i in range(num_classes):
        for j in range(i + 1, num_classes):
            # Images where both labels are positive
            both_pos = (labels[:, i] == 1) & (labels[:, j] == 1)
            n_both = both_pos.sum()
            if n_both < 5:
                continue
            # Both correctly predicted on clean, both flipped on adv
            clean_correct_i = clean_preds[both_pos, i] == labels[both_pos, i]
            clean_correct_j = clean_preds[both_pos, j] == labels[both_pos, j]
            adv_wrong_i = adv_preds[both_pos, i] != labels[both_pos, i]
            adv_wrong_j = adv_preds[both_pos, j] != labels[both_pos, j]
            joint_flip = (clean_correct_i & clean_correct_j & adv_wrong_i & adv_wrong_j).sum()
            rate = float(joint_flip) / float((clean_correct_i & clean_correct_j).sum() + 1e-8)
            name_i = label_names[i] if i < len(label_names) else f"class_{i}"
            name_j = label_names[j] if j < len(label_names) else f"class_{j}"
            pair_rates.append((name_i, name_j, rate))

    pair_rates.sort(key=lambda t: t[2], reverse=True)
    return pair_rates[:top_k]


# ---------------------------------------------------------------------------
# Model loading helpers
# ---------------------------------------------------------------------------


def load_multilabel_model(
    model_name: str, num_classes: int, device: torch.device
) -> nn.Module:
    """Load a torchvision model adapted for multi-label classification.

    The final fully-connected layer is replaced to output *num_classes*
    logits (no sigmoid -- we use BCEWithLogitsLoss).
    """
    if model_name == "resnet101":
        model = models.resnet101(weights=models.ResNet101_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "resnet50":
        model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {model_name}")

    model = model.to(device).eval()
    return model


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------


def evaluate_attack(
    model: nn.Module,
    dataloader: DataLoader,
    attack_fn,
    device: torch.device,
    label_names: List[str],
    **attack_kwargs,
) -> Dict:
    """Run attack on all batches and return aggregated metrics.

    Args:
        model:         multi-label classifier.
        dataloader:    yields (images, labels) batches.
        attack_fn:     callable(model, images, labels, ...) -> adv_images.
        device:        torch device.
        label_names:   list of class names.
        **attack_kwargs: forwarded to attack_fn.

    Returns:
        Dictionary with clean_metrics, adv_metrics, asr, and top
        vulnerable pairs.
    """
    criterion = nn.BCEWithLogitsLoss()

    all_clean_scores: List[np.ndarray] = []
    all_adv_scores: List[np.ndarray] = []
    all_labels: List[np.ndarray] = []

    model.eval()
    for images, labels in tqdm(dataloader, desc="Evaluating"):
        images = images.to(device)
        labels = labels.to(device).float()

        # Clean predictions
        with torch.no_grad():
            clean_logits = model(images)
        clean_probs = torch.sigmoid(clean_logits).cpu().numpy()

        # Adversarial predictions
        adv_images = attack_fn(
            model, images, labels, criterion=criterion, **attack_kwargs
        )
        with torch.no_grad():
            adv_logits = model(adv_images)
        adv_probs = torch.sigmoid(adv_logits).cpu().numpy()

        all_clean_scores.append(clean_probs)
        all_adv_scores.append(adv_probs)
        all_labels.append(labels.cpu().numpy())

    clean_scores = np.concatenate(all_clean_scores, axis=0)
    adv_scores = np.concatenate(all_adv_scores, axis=0)
    gt_labels = np.concatenate(all_labels, axis=0)

    clean_met = compute_multilabel_metrics(clean_scores, gt_labels)
    adv_met = compute_multilabel_metrics(adv_scores, gt_labels)
    asr = attack_success_rate(
        (clean_scores >= 0.5).astype(np.float32),
        (adv_scores >= 0.5).astype(np.float32),
        gt_labels,
    )
    pairs = label_pair_vulnerability(clean_scores, adv_scores, gt_labels, label_names)

    return {
        "clean_metrics": clean_met,
        "adv_metrics": adv_met,
        "attack_success_rate": asr,
        "vulnerable_pairs": pairs,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate adversarial attacks on multi-label classifiers."
    )
    parser.add_argument("--model", type=str, default="resnet101",
                        help="Model architecture name.")
    parser.add_argument("--attack_type", type=str, default="pgd",
                        choices=["fgsm", "pgd", "semantic"],
                        help="Attack method.")
    parser.add_argument("--epsilon", type=float, default=8 / 255,
                        help="L-inf perturbation budget.")
    parser.add_argument("--dataset", type=str, default="voc",
                        choices=["voc", "coco"],
                        help="Dataset name.")
    parser.add_argument("--data_dir", type=str, default="data/",
                        help="Root data directory.")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--num_steps", type=int, default=20,
                        help="PGD / semantic attack steps.")
    parser.add_argument("--output_dir", type=str, default="results/tables")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_classes = 20 if args.dataset == "voc" else 80

    print(f"[INFO] Model={args.model}, Attack={args.attack_type}, "
          f"eps={args.epsilon:.4f}, Dataset={args.dataset}, Device={device}")

    model = load_multilabel_model(args.model, num_classes, device)

    # In a full setup a real dataset loader would be instantiated here.
    # Placeholder: users should plug in their own DataLoader.
    print("[WARN] No dataloader configured -- provide your own DataLoader "
          "pointing to the dataset images and labels.")
    print("[INFO] Attack evaluation pipeline is ready.  "
          "Call evaluate_attack() with a populated DataLoader.")


if __name__ == "__main__":
    main()
