#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Train a 4-class health status model with Focal Loss + targeted augmentation.
Classes: 健康 (healthy) / 缺水 (water) / 虫害 (pest) / 营养过剩 (nutrient excess)

Usage:
    python models/train_health.py               # Full training (4-class, Focal Loss)
    python models/train_health.py --quick       # Fast training
    python models/train_health.py --data_dir data_health  # Custom data path (English)
"""

import os
import sys
import time
import copy
import argparse
import numpy as np
import torch.nn.functional as F
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.model import FlowerClassifier, save_model, HEALTH_NAMES

# Paths
BEST_HEALTH_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "weights", "best_health.pth")
DATA_DIR_DEFAULT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                "data_health_cn")  # 4-class: 健康/缺水/虫害/营养过剩


def get_health_loaders(batch_size=32, num_workers=0, data_dir=None):
    """Create data loaders for health classification (3 classes)."""
    if data_dir is None:
        data_dir = DATA_DIR_DEFAULT

    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Health dataset not found: {data_dir}\n"
                                f"Run: python prepare_health_data.py")

    train_dir = os.path.join(data_dir, "train")
    val_dir = os.path.join(data_dir, "val")
    test_dir = os.path.join(data_dir, "test")

    # Stronger augmentation to combat overfitting
    train_transforms = transforms.Compose([
        transforms.RandomResizedCrop(224, scale=(0.5, 1.0)),        # More aggressive crop
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=45),                       # ±45 degrees
        transforms.ColorJitter(                                      # Stronger color jitter
            brightness=0.4, contrast=0.4, saturation=0.4, hue=0.15
        ),
        transforms.RandomGrayscale(p=0.1),                          # Random grayscale
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),  # Random blur
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomErasing(p=0.2, scale=(0.02, 0.1)),         # Random erasing
    ])

    eval_transforms = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_ds = datasets.ImageFolder(train_dir, transform=train_transforms)
    val_ds = datasets.ImageFolder(val_dir, transform=eval_transforms)
    test_ds = datasets.ImageFolder(test_dir, transform=eval_transforms)

    print(f"Health dataset classes: {train_ds.classes}")
    for i, cls in enumerate(train_ds.classes):
        print(f"  {i}: {cls}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False,
                             num_workers=num_workers, pin_memory=True)

    print(f"Health DataLoader: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")
    return train_loader, val_loader, test_loader, len(train_ds.classes)


class FocalLoss(torch.nn.Module):
    """
    Focal Loss: focuses training on hard-to-classify samples.
    FL(p_t) = -alpha_t * (1 - p_t)^gamma * log(p_t)

    gamma=2: standard; gamma=0: reduces to CrossEntropy
    alpha: per-class weights for class imbalance
    """
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha          # Tensor of per-class weights or None
        self.gamma = gamma           # Focusing parameter
        self.reduction = reduction

    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')
        pt = torch.exp(-ce_loss)     # p_t = probability of correct class
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        if self.alpha is not None:
            if self.alpha.device != inputs.device:
                self.alpha = self.alpha.to(inputs.device)
            at = self.alpha.gather(0, targets)
            focal_loss = at * focal_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


def parse_args():
    p = argparse.ArgumentParser(description="Health Status Model Training")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--epochs_stage1", type=int, default=10)
    p.add_argument("--epochs_stage2", type=int, default=15)
    p.add_argument("--lr_stage1", type=float, default=1e-3)
    p.add_argument("--lr_stage2", type=float, default=1e-4)
    p.add_argument("--device", type=str, default="auto")
    p.add_argument("--quick", action="store_true", help="Fast training mode")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--data_dir", type=str, default=None)
    p.add_argument("--label_smoothing", type=float, default=0.1,
                   help="Label smoothing factor (default: 0.1, set 0 to disable)")
    p.add_argument("--weight_decay", type=float, default=1e-3,
                   help="Weight decay for regularization (default: 1e-3)")
    p.add_argument("--focal_gamma", type=float, default=2.0,
                   help="Focal Loss gamma (default: 2.0, set 0 for CrossEntropy)")
    p.add_argument("--use_focal", action="store_true", default=True,
                   help="Use Focal Loss instead of CrossEntropyLoss (default: True)")
    return p.parse_args()


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * images.size(0)
        _, preds = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (preds == labels).sum().item()
    return running_loss / total, correct / total


def validate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0
    all_labels, all_preds = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            running_loss += loss.item() * images.size(0)
            _, preds = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (preds == labels).sum().item()
            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(preds.cpu().tolist())
    return running_loss / total, correct / total, all_labels, all_preds


def analyze_confidence(model, loader, device):
    """Analyze prediction confidence distribution across classes."""
    import numpy as np
    from collections import defaultdict

    model.eval()
    conf_by_class = defaultdict(list)

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)
            confs, preds = probs.max(dim=1)

            for i in range(len(labels)):
                cls = labels[i].item()
                conf_by_class[cls].append((confs[i].item(), preds[i].item() == cls))

    health_names = HEALTH_NAMES
    print(f"  {'Class':<14} {'Avg Conf':<10} {'Std':<10} {'>0.95':<10} {'>0.99':<10} {'Acc':<10}")
    print(f"  {'-'*64}")
    for cls in sorted(conf_by_class.keys()):
        vals = conf_by_class[cls]
        confs = [v[0] for v in vals]
        corrects = [v[1] for v in vals]
        acc = sum(corrects) / len(corrects)
        over95 = sum(1 for c in confs if c > 0.95)
        over99 = sum(1 for c in confs if c > 0.99)
        name = health_names[cls] if cls < len(health_names) else f'Class{cls}'
        print(f"  {name:<14} {np.mean(confs):.4f}     {np.std(confs):.4f}     "
              f"{over95}/{len(confs):<8} {over99}/{len(confs):<8} {acc:.4f}")

    all_confs = [v[0] for vals in conf_by_class.values() for v in vals]
    print(f"\n  Overall: avg_conf={np.mean(all_confs):.4f}, std={np.std(all_confs):.4f}, "
          f">0.95={sum(1 for c in all_confs if c>0.95)}/{len(all_confs)}, "
          f">0.99={sum(1 for c in all_confs if c>0.99)}/{len(all_confs)}")


def main():
    args = parse_args()

    if args.quick:
        args.epochs_stage1 = 3
        args.epochs_stage2 = 5
        print("[Quick] Fast training mode")

    device = torch.device("cuda" if torch.cuda.is_available() and args.device == "auto"
                          else args.device if args.device != "auto" else "cpu")

    print("=" * 60)
    print("  Health Status Model Training (3-class)")
    print("=" * 60)
    print(f"  Device: {device}")
    print(f"  Stage 1: {args.epochs_stage1} epochs (LR={args.lr_stage1})")
    print(f"  Stage 2: {args.epochs_stage2} epochs (LR={args.lr_stage2})")
    print("=" * 60)

    # Load data
    print("\n[1/4] Loading health dataset...")
    train_loader, val_loader, test_loader, num_classes = \
        get_health_loaders(args.batch_size, args.num_workers, args.data_dir)

    # Create model
    print("\n[2/4] Creating model...")
    print("\n--- Stage 1: Train classification head (backbone frozen) ---")
    model = FlowerClassifier(num_classes=num_classes, freeze_backbone=True)
    model = model.to(device)

    # Focal Loss: focuses on hard-to-classify samples, prevents easy-class dominance
    if args.use_focal:
        criterion = FocalLoss(gamma=args.focal_gamma)
        print(f"  Loss: Focal Loss (gamma={args.focal_gamma})")
    else:
        criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
        print(f"  Loss: CrossEntropy (label_smoothing={args.label_smoothing})")

    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=args.lr_stage1, weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    print(f"  Weight decay: {args.weight_decay}")

    best_val_acc = 0.0
    best_state = None

    # Stage 1
    since = time.time()
    for epoch in range(args.epochs_stage1):
        print(f"\nEpoch [{epoch + 1}/{args.epochs_stage1}]")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        print(f"  Train Loss: {train_loss:.4f} | Acc: {train_acc*100:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f} | Acc: {val_acc*100:.2f}%")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    t1 = time.time() - since
    print(f"\nStage 1 done! Time: {t1//60:.0f}m{t1%60:.0f}s | Best val acc: {best_val_acc*100:.2f}%")
    if best_state:
        model.load_state_dict(best_state)

    # Stage 2: Fine-tune
    print(f"\n--- Stage 2: Full model fine-tuning (LR={args.lr_stage2}) ---")
    model.unfreeze_backbone()
    optimizer = optim.Adam([
        {'params': model.backbone.fc.parameters(), 'lr': args.lr_stage2 * 10},
        {'params': [p for n, p in model.backbone.named_parameters() if not n.startswith('fc')],
         'lr': args.lr_stage2},
    ], weight_decay=args.weight_decay)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    best_val_acc = 0.0
    best_state = None

    since = time.time()
    for epoch in range(args.epochs_stage2):
        print(f"\nEpoch [{epoch + 1}/{args.epochs_stage2}]")
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, _, _ = validate(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        print(f"  Train Loss: {train_loss:.4f} | Acc: {train_acc*100:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f} | Acc: {val_acc*100:.2f}%")
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

    t2 = time.time() - since
    print(f"\nStage 2 done! Time: {t2//60:.0f}m{t2%60:.0f}s | Best val acc: {best_val_acc*100:.2f}%")
    if best_state:
        model.load_state_dict(best_state)

    # Evaluate
    print("\n[3/4] Evaluating on test set...")
    test_loss, test_acc, all_labels, all_preds = validate(model, test_loader, criterion, device)
    print(f"  Test Loss: {test_loss:.4f} | Test Acc: {test_acc*100:.2f}%")

    from sklearn.metrics import classification_report, precision_recall_fscore_support
    # Get actual class names from the dataset
    class_names = test_loader.dataset.classes
    print(f"\nClasses: {class_names}")
    print(classification_report(all_labels, all_preds, target_names=class_names, zero_division=0))

    # Per-class precision/recall table
    prec, rec, f1, support = precision_recall_fscore_support(
        all_labels, all_preds, zero_division=0
    )
    print(f"\n{'Class':<14} {'Precision':<12} {'Recall':<12} {'F1':<12} {'Support':<10}")
    print('-' * 60)
    for i, name in enumerate(class_names):
        print(f'{name:<14} {prec[i]:.4f}       {rec[i]:.4f}       {f1[i]:.4f}       {support[i]:<10}')
    print(f'{"macro avg":<14} {np.mean(prec):.4f}       {np.mean(rec):.4f}       {np.mean(f1):.4f}')
    print(f'{"weighted avg":<14} {np.average(prec, weights=support):.4f}       {np.average(rec, weights=support):.4f}       {np.average(f1, weights=support):.4f}')

    # ---- Confidence calibration analysis ----
    print("\n--- Confidence Distribution Analysis ---")
    analyze_confidence(model, test_loader, device)

    # Save
    print("\n[4/4] Saving model...")
    save_model(model, BEST_HEALTH_PATH)
    print(f"\n[DONE] Health model saved to: {BEST_HEALTH_PATH}")


if __name__ == "__main__":
    main()
