"""
模型训练脚本
基于迁移学习的植物发育期识别模型训练流程：
1. 冻结骨干网络 → 训练分类头（warmup 阶段）
2. 解冻全网络 → 以较低学习率微调（fine-tune 阶段）
3. 评估模型性能并保存最优权重

使用方法：
    # 完整训练（推荐）
    python models/train.py

    # 快速训练（较少 epoch，用于快速验证）
    python models/train.py --quick

    # 指定设备
    python models/train.py --device cuda
"""

import os
import sys
import time
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau

# 将项目根目录加入 Python 路径
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.dataset import get_data_loaders
from models.model import (FlowerClassifier, MultiTaskFlowerClassifier,
                          save_model, BEST_MODEL_PATH)
from utils.metrics import compute_metrics, format_metrics, plot_training_curves


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(description="植物发育期识别模型训练脚本")
    parser.add_argument("--batch_size", type=int, default=32,
                        help="批次大小 (默认: 32)")
    parser.add_argument("--epochs_stage1", type=int, default=20,
                        help="阶段1（仅训练分类头）的 epoch 数 (默认: 20)")
    parser.add_argument("--epochs_stage2", type=int, default=35,
                        help="阶段2（全模型微调）的 epoch 数 (默认: 35)")
    parser.add_argument("--lr_stage1", type=float, default=1e-3,
                        help="阶段1 学习率 (默认: 1e-3)")
    parser.add_argument("--lr_stage2", type=float, default=1e-4,
                        help="阶段2 学习率 (默认: 1e-4)")
    parser.add_argument("--device", type=str, default="auto",
                        help="训练设备: 'cuda', 'cpu', 或 'auto' (默认: auto)")
    parser.add_argument("--quick", action="store_true",
                        help="快速训练模式（减少 epoch 数量）")
    parser.add_argument("--num_workers", type=int, default=0,
                        help="数据加载子进程数 (默认: 0)")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="数据集目录 (默认: 项目根目录下的 data/)")
    parser.add_argument("--multitask", action="store_true",
                        help="Use multi-task model (stage + health dual heads)")
    parser.add_argument("--stage_weight", type=float, default=1.0,
                        help="Stage loss weight (default: 1.0)")
    parser.add_argument("--health_weight", type=float, default=0.5,
                        help="Health loss weight for multi-task (default: 0.5)")
    return parser.parse_args()


def compute_class_weights_from_loader(loader, num_classes=6):
    """
    从训练数据加载器计算类别权重
    用于加权损失函数，解决样本不均衡问题。
    少数类获得更高的损失权重，迫使模型更关注这些类别。

    参数:
        loader:      训练数据加载器
        num_classes: 类别总数（默认6个植物发育阶段）

    返回:
        class_weights: shape (num_classes,) 的 Tensor，可直接传入 CrossEntropyLoss
    """
    label_counts = np.zeros(num_classes, dtype=np.float64)

    for _, labels in loader:
        for lbl in labels.numpy():
            label_counts[int(lbl)] += 1

    # 避免除零，给每个类别至少加 1 的平滑
    label_counts = label_counts + 1.0

    # 计算权重：总样本数 / (类别数 * 该类别样本数)
    total = label_counts.sum()
    class_weights = total / (num_classes * label_counts)

    # 裁剪极端权重，避免少数极端样本主导训练
    class_weights = np.clip(class_weights, 0.5, 5.0)

    print(f"  类别权重已计算 (加权损失): min={class_weights.min():.2f}, "
          f"max={class_weights.max():.2f}, median={np.median(class_weights):.2f}")

    return torch.from_numpy(class_weights).float()


def train_one_epoch(model, dataloader, criterion, optimizer, device,
                    multitask=False, health_criterion=None, stage_w=1.0, health_w=0.5):
    """Train one epoch. Supports multi-task with dual loss."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()

        if multitask:
            stage_logits, health_logits = model(images)
            loss_stage = criterion(stage_logits, labels)
            # Health: use stage labels as weak proxy for health
            # (stages 0-2 → healthy, 3 → water stress, 4-5 → pest)
            health_labels = torch.zeros_like(labels)
            health_labels[labels >= 4] = 2  # pest
            health_labels[labels == 3] = 1  # water stress
            loss_health = health_criterion(health_logits, health_labels)
            loss = stage_w * loss_stage + health_w * loss_health
            _, predicted = torch.max(stage_logits, 1)
        else:
            outputs = model(images)
            loss = criterion(outputs, labels)
            _, predicted = torch.max(outputs, 1)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        if (batch_idx + 1) % 20 == 0:
            print(f"  Batch [{batch_idx + 1}/{len(dataloader)}] "
                  f"Loss: {loss.item():.4f}, Acc: {100*correct/total:.2f}%")

    epoch_loss = running_loss / total
    epoch_acc = correct / total

    return epoch_loss, epoch_acc


def validate(model, dataloader, criterion, device, multitask=False):
    """Validate model. Supports multi-task (only stage accuracy is reported)."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_labels = []
    all_preds = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            if multitask:
                stage_logits, _ = model(images)
                loss = criterion(stage_logits, labels)
                _, predicted = torch.max(stage_logits, 1)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)
                _, predicted = torch.max(outputs, 1)

            running_loss += loss.item() * images.size(0)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().tolist())
            all_preds.extend(predicted.cpu().tolist())

    val_loss = running_loss / total
    val_acc = correct / total

    return val_loss, val_acc, all_labels, all_preds


def main():
    """主训练流程"""
    args = parse_args()

    # 快速训练模式：减少 epoch
    if args.quick:
        args.epochs_stage1 = 3
        args.epochs_stage2 = 5
        print("[Quick] Fast training mode enabled")

    # 设备选择
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    print("=" * 60)
    print("  植物发育期识别模型 - 迁移学习训练")
    print("=" * 60)
    print(f"  训练设备: {device}")
    print(f"  批次大小: {args.batch_size}")
    print(f"  阶段1 Epochs: {args.epochs_stage1} (LR: {args.lr_stage1})")
    print(f"  阶段2 Epochs: {args.epochs_stage2} (LR: {args.lr_stage2})")
    print("=" * 60)

    # ---- 加载数据集 ----
    print("\n[1/4] 加载数据集...")
    train_loader, val_loader, test_loader, num_classes = \
        get_data_loaders(batch_size=args.batch_size, num_workers=args.num_workers,
                         data_dir=args.data_dir)

    # 计算类别权重并创建加权损失函数
    # 对少数类别赋予更高权重，防止模型偏向样本多的大类
    print("\n  计算类别权重...")
    class_weights = compute_class_weights_from_loader(train_loader, num_classes=num_classes)
    class_weights = class_weights.to(device)

    # ---- Create model ----
    print("\n[2/4] Creating model...")

    if args.multitask:
        print("\n  [Multi-Task Mode] Dual heads: stage (6-class) + health (3-class)")
        model = MultiTaskFlowerClassifier(num_stages=num_classes, num_health=3,
                                          freeze_backbone=True)
        MULTITASK = True
    else:
        model = FlowerClassifier(num_classes=num_classes, freeze_backbone=True)
        MULTITASK = False
    model = model.to(device)

    # Stage 1: freeze backbone, train heads only
    print("\n--- Stage 1: Train heads (backbone frozen) ---")
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    # For multi-task, we use the same loss for both heads since health labels
    # may not be available; stage loss dominates with stage_weight
    if args.multitask:
        health_criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()),
                           lr=args.lr_stage1, weight_decay=1e-4)

    # 学习率调度器：当验证损失连续3个epoch不下降时降低学习率
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                  patience=3)

    # 训练阶段1
    best_val_acc = 0.0
    best_model_state = None
    stage1_train_losses, stage1_val_losses = [], []
    stage1_train_accs, stage1_val_accs = [], []

    since = time.time()
    for epoch in range(args.epochs_stage1):
        print(f"\nEpoch [{epoch + 1}/{args.epochs_stage1}]")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            multitask=MULTITASK, health_criterion=health_criterion if args.multitask else None,
            stage_w=args.stage_weight, health_w=args.health_weight,
        )
        val_loss, val_acc, _, _ = validate(
            model, val_loader, criterion, device, multitask=MULTITASK,
        )

        scheduler.step(val_loss)

        stage1_train_losses.append(train_loss)
        stage1_val_losses.append(val_loss)
        stage1_train_accs.append(train_acc)
        stage1_val_accs.append(val_acc)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc*100:.2f}%")

        # 保存最优模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())

    stage1_time = time.time() - since
    print(f"\n阶段1 完成！耗时: {stage1_time//60:.0f}分{stage1_time%60:.0f}秒")
    print(f"阶段1 最佳验证准确率: {best_val_acc*100:.2f}%")

    # 加载阶段1最优权重
    if best_model_state:
        model.load_state_dict(best_model_state)

    # ---- 阶段2：解冻全网络微调 ----
    print(f"\n--- 阶段2: 全模型微调（学习率: {args.lr_stage2}） ---")
    model.unfreeze_backbone()

    # 使用更小的学习率微调全网络
    # 分类头使用较大学习率，骨干网络使用较小学习率
    optimizer = optim.Adam([
        {'params': model.backbone.fc.parameters(), 'lr': args.lr_stage2 * 10},
        {'params': [p for n, p in model.backbone.named_parameters() if not n.startswith('fc')],
         'lr': args.lr_stage2}
    ], weight_decay=1e-4)

    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5,
                                  patience=4)

    stage2_train_losses, stage2_val_losses = [], []
    stage2_train_accs, stage2_val_accs = [], []
    best_val_acc = 0.0
    best_model_state = None

    since = time.time()
    for epoch in range(args.epochs_stage2):
        print(f"\nEpoch [{epoch + 1}/{args.epochs_stage2}]")

        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
            multitask=MULTITASK, health_criterion=health_criterion if args.multitask else None,
            stage_w=args.stage_weight, health_w=args.health_weight,
        )
        val_loss, val_acc, _, _ = validate(
            model, val_loader, criterion, device, multitask=MULTITASK,
        )

        scheduler.step(val_loss)

        stage2_train_losses.append(train_loss)
        stage2_val_losses.append(val_loss)
        stage2_train_accs.append(train_acc)
        stage2_val_accs.append(val_acc)

        print(f"  Train Loss: {train_loss:.4f} | Train Acc: {train_acc*100:.2f}%")
        print(f"  Val   Loss: {val_loss:.4f} | Val   Acc: {val_acc*100:.2f}%")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = copy.deepcopy(model.state_dict())

    stage2_time = time.time() - since
    print(f"\n阶段2 完成！耗时: {stage2_time//60:.0f}分{stage2_time%60:.0f}秒")
    print(f"阶段2 最佳验证准确率: {best_val_acc*100:.2f}%")

    # 加载最佳模型
    if best_model_state:
        model.load_state_dict(best_model_state)

    # ---- 测试评估 ----
    print("\n[3/4] 在测试集上评估模型...")
    test_loss, test_acc, all_labels, all_preds = validate(
        model, test_loader, criterion, device, multitask=MULTITASK,
    )
    metrics = compute_metrics(all_labels, all_preds, num_classes=num_classes)
    print(format_metrics(metrics))

    # ---- 保存模型 ----
    print("\n[4/4] 保存模型权重...")
    save_model(model, BEST_MODEL_PATH)

    # ---- 合并训练曲线并绘图 ----
    all_train_losses = stage1_train_losses + stage2_train_losses
    all_val_losses = stage1_val_losses + stage2_val_losses
    all_train_accs = stage1_train_accs + stage2_train_accs
    all_val_accs = stage1_val_accs + stage2_val_accs

    plot_training_curves(
        all_train_losses, all_val_losses,
        all_train_accs, all_val_accs,
        save_path=os.path.join(os.path.dirname(BEST_MODEL_PATH), "training_curves.png")
    )

    print("\n" + "=" * 60)
    print("  训练完成！")
    print(f"  测试集准确率: {test_acc*100:.2f}%")
    print(f"  模型已保存至: {BEST_MODEL_PATH}")
    print("=" * 60)


if __name__ == "__main__":
    main()
