#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic-Aware Multi-Label Adversarial Attacks -- Exploration Notebook
=====================================================================

This script is structured as a notebook-style exploration pipeline.  Each
section is self-contained and can be run independently in an interactive
Python session or converted to a Jupyter notebook with ``jupytext``.

Sections
--------
1. Dataset & label statistics
2. Label co-occurrence study
3. Attack generation (FGSM / PGD / Semantic)
4. mAP evaluation and comparison
5. Per-label vulnerability ranking
6. Transferability snapshot
7. Defense evaluation
8. Summary tables

Author: Ebenezer Tarubinga, Korea University
Supervisor: Prof. Seong-Whan Lee
"""

# %% [markdown]
# # 0. Imports and Setup

# %%
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.attack_effectiveness import (
    attack_success_rate,
    compute_multilabel_metrics,
    fgsm_attack,
    load_multilabel_model,
    per_label_metrics,
    pgd_attack,
    semantic_aware_attack,
)
from evaluation.label_cooccurrence import (
    build_cooccurrence_matrix,
    compute_conditional_probabilities,
    find_strong_correlations,
)

# Matplotlib defaults
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 13,
})
sns.set_style("whitegrid")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUTPUT_DIR = PROJECT_ROOT / "results" / "figures"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

VOC_LABELS = [
    "aeroplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat",
    "chair", "cow", "diningtable", "dog", "horse", "motorbike", "person",
    "pottedplant", "sheep", "sofa", "train", "tvmonitor",
]

print(f"Device: {DEVICE}")
print(f"Output: {OUTPUT_DIR}")


# %% [markdown]
# # 1. Dataset & Label Statistics
#
# We use synthetic data here to demonstrate the full pipeline.  Replace with
# real VOC / COCO loaders for actual experiments.

# %%
NUM_SAMPLES = 500
NUM_CLASSES = 20
rng = np.random.RandomState(42)

# Synthetic binary label matrix (mimicking VOC class frequencies)
label_probs = rng.dirichlet(np.ones(NUM_CLASSES)) * 3
label_probs = np.clip(label_probs, 0.05, 0.60)
synthetic_labels = (rng.rand(NUM_SAMPLES, NUM_CLASSES) < label_probs).astype(np.float32)

print(f"Synthetic dataset: {NUM_SAMPLES} images, {NUM_CLASSES} classes")
print(f"Label frequency range: {synthetic_labels.mean(0).min():.2f} -- "
      f"{synthetic_labels.mean(0).max():.2f}")


# %% [markdown]
# # 2. Label Co-occurrence Study

# %%
cooccur = build_cooccurrence_matrix(synthetic_labels)
label_counts = synthetic_labels.sum(axis=0)
cond_prob = compute_conditional_probabilities(cooccur, label_counts)

strong = find_strong_correlations(cond_prob, VOC_LABELS, threshold=0.25)
print(f"\nStrong label pairs (P >= 0.25): {len(strong)}")
for src, tgt, p in strong[:10]:
    print(f"  P({tgt} | {src}) = {p:.3f}")

# Heatmap
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cond_prob, xticklabels=VOC_LABELS, yticklabels=VOC_LABELS,
            cmap="YlOrRd", annot=True, fmt=".2f", linewidths=0.3, ax=ax)
ax.set_title("Synthetic Label Conditional Probability")
plt.xticks(rotation=45, ha="right", fontsize=7)
plt.yticks(fontsize=7)
plt.tight_layout()
fig.savefig(OUTPUT_DIR / "notebook_cooccurrence_heatmap.png")
plt.show()
plt.close(fig)


# %% [markdown]
# # 3. Attack Generation
#
# We load a ResNet-101 and generate adversarial examples with all three
# attack methods.

# %%
model = load_multilabel_model("resnet101", NUM_CLASSES, DEVICE)
criterion = nn.BCEWithLogitsLoss()
epsilon = 8 / 255

# Synthetic image batch (replace with real images)
images = torch.rand(8, 3, 224, 224, device=DEVICE)
labels = torch.tensor(synthetic_labels[:8], device=DEVICE)

adv_fgsm = fgsm_attack(model, images, labels, epsilon, criterion)
adv_pgd = pgd_attack(model, images, labels, epsilon, criterion, num_steps=20)

# Synthetic co-occurrence for semantic attack
cooccur_tensor = torch.tensor(cond_prob, dtype=torch.float32, device=DEVICE)
adv_sem = semantic_aware_attack(model, images, labels, epsilon, criterion,
                                cooccurrence_matrix=cooccur_tensor, num_steps=20)

print(f"FGSM  max perturbation: {(adv_fgsm - images).abs().max():.4f}")
print(f"PGD   max perturbation: {(adv_pgd - images).abs().max():.4f}")
print(f"Sem.  max perturbation: {(adv_sem - images).abs().max():.4f}")


# %% [markdown]
# # 4. mAP Evaluation

# %%
def quick_eval(model: nn.Module, imgs: torch.Tensor,
               gt: torch.Tensor) -> dict:
    """Quick mAP evaluation on a small batch."""
    model.eval()
    with torch.no_grad():
        logits = model(imgs)
    probs = torch.sigmoid(logits).cpu().numpy()
    gt_np = gt.cpu().numpy()
    return compute_multilabel_metrics(probs, gt_np)


clean_metrics = quick_eval(model, images, labels)
fgsm_metrics = quick_eval(model, adv_fgsm, labels)
pgd_metrics = quick_eval(model, adv_pgd, labels)
sem_metrics = quick_eval(model, adv_sem, labels)

print("\n--- mAP Comparison ---")
print(f"  Clean:    {clean_metrics['mAP']:.4f}")
print(f"  FGSM:     {fgsm_metrics['mAP']:.4f}")
print(f"  PGD:      {pgd_metrics['mAP']:.4f}")
print(f"  Semantic: {sem_metrics['mAP']:.4f}")


# %% [markdown]
# # 5. Per-Label Vulnerability Ranking

# %%
model.eval()
with torch.no_grad():
    clean_logits = model(images)
    adv_logits = model(adv_sem)

clean_probs = torch.sigmoid(clean_logits).cpu().numpy()
adv_probs = torch.sigmoid(adv_logits).cpu().numpy()
gt_np = labels.cpu().numpy()

per_label = per_label_metrics(clean_probs, gt_np, VOC_LABELS)
per_label_adv = per_label_metrics(adv_probs, gt_np, VOC_LABELS)

print("\n--- Per-Label AP (Clean vs Semantic Attack) ---")
for name in VOC_LABELS:
    ap_clean = per_label[name]["AP"]
    ap_adv = per_label_adv[name]["AP"]
    drop = ap_clean - ap_adv
    print(f"  {name:>15s}  clean={ap_clean:.3f}  adv={ap_adv:.3f}  drop={drop:+.3f}")


# %% [markdown]
# # 6. Transferability Snapshot
#
# Quick check: do adversarial examples from ResNet-101 transfer to ResNet-50?

# %%
target_model = load_multilabel_model("resnet50", NUM_CLASSES, DEVICE)
target_metrics_pgd = quick_eval(target_model, adv_pgd, labels)
target_metrics_sem = quick_eval(target_model, adv_sem, labels)

print("\n--- Transfer to ResNet-50 ---")
print(f"  PGD adversarials      mAP: {target_metrics_pgd['mAP']:.4f}")
print(f"  Semantic adversarials mAP: {target_metrics_sem['mAP']:.4f}")


# %% [markdown]
# # 7. Defense Evaluation (JPEG Compression)

# %%
from evaluation.defense_evaluation import jpeg_compression_defense

defended_pgd = jpeg_compression_defense(adv_pgd, quality=75)
defended_sem = jpeg_compression_defense(adv_sem, quality=75)

def_pgd_metrics = quick_eval(model, defended_pgd, labels)
def_sem_metrics = quick_eval(model, defended_sem, labels)

print("\n--- JPEG Defense (quality=75) ---")
print(f"  PGD  after defense mAP:      {def_pgd_metrics['mAP']:.4f}")
print(f"  Semantic after defense mAP:   {def_sem_metrics['mAP']:.4f}")
print(f"  PGD  recovery:  +{def_pgd_metrics['mAP'] - pgd_metrics['mAP']:.4f}")
print(f"  Sem. recovery:  +{def_sem_metrics['mAP'] - sem_metrics['mAP']:.4f}")


# %% [markdown]
# # 8. Summary Table

# %%
print("\n" + "=" * 65)
print(f"{'Attack':<15} {'Clean mAP':>10} {'Adv mAP':>10} {'Defended mAP':>14}")
print("-" * 65)
print(f"{'FGSM':<15} {clean_metrics['mAP']:>10.4f} {fgsm_metrics['mAP']:>10.4f} {'--':>14}")
print(f"{'PGD':<15} {clean_metrics['mAP']:>10.4f} {pgd_metrics['mAP']:>10.4f} {def_pgd_metrics['mAP']:>14.4f}")
print(f"{'Semantic':<15} {clean_metrics['mAP']:>10.4f} {sem_metrics['mAP']:>10.4f} {def_sem_metrics['mAP']:>14.4f}")
print("=" * 65)

print("\nEvaluation complete.  See results/figures/ for saved plots.")
