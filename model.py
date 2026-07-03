"""
Model module - Multi-task plant growth stage + health status recognition
Uses ResNet50 transfer learning with dual classification heads.

Architecture:
    Shared ResNet50 backbone (2048-dim features)
    ├── Stage Head:  2048 → 256 → 6  (growth stages)
    └── Health Head: 2048 → 256 → 3  (healthy / water stress / pest)
"""

import os
import sys
import torch
import torch.nn as nn
from torchvision import models


# ---- Path setup (PyInstaller-compatible) ----
if getattr(sys, 'frozen', False):
    _MODEL_DIR = os.path.join(sys._MEIPASS, "models")
else:
    _MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

WEIGHTS_DIR = os.path.join(_MODEL_DIR, "weights")
BEST_MODEL_PATH = os.path.join(WEIGHTS_DIR, "best_model.pth")
BEST_HEALTH_PATH = os.path.join(WEIGHTS_DIR, "best_health.pth")

# 6 growth stages
STAGE_NAMES = ["Seedling", "Growing", "Budding", "Flowering", "Fruiting", "Senescence"]
# Chinese aliases for UI display
STAGE_NAMES_CN = ["幼苗期", "生长期", "花蕾期", "开花期", "结果期", "衰老期"]

# 4 health statuses
HEALTH_NAMES = ["Healthy", "WaterStress", "Pest", "NutrientExcess"]
HEALTH_NAMES_CN = ["健康", "缺水", "虫害", "营养过剩"]


# ============================================================================
# Multi-Task Model
# ============================================================================
class MultiTaskFlowerClassifier(nn.Module):
    """
    Multi-task plant analysis model.
    Shared ResNet50 backbone with two independent classification heads.

    Stage Head:  2048 → 256 → 6  (growth stage)
    Health Head: 2048 → 256 → 3  (health status)
    """

    def __init__(self, num_stages=6, num_health=4, freeze_backbone=False):
        super(MultiTaskFlowerClassifier, self).__init__()

        # Shared backbone
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        in_features = self.backbone.fc.in_features  # 2048

        # Remove original fc layer
        self.backbone.fc = nn.Identity()

        # ---- Stage Head (growth stage: 6 classes) ----
        self.stage_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_stages),
        )

        # ---- Health Head (health status: 4 classes) ----
        self.health_head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_health),
        )

        self.num_stages = num_stages
        self.num_health = num_health

        if freeze_backbone:
            self.freeze_backbone()

    def forward(self, x):
        """
        Returns:
            stage_logits:  (batch, 6)
            health_logits: (batch, 3)
        """
        features = self.backbone(x)
        stage_out = self.stage_head(features)
        health_out = self.health_head(features)
        return stage_out, health_out

    def freeze_backbone(self):
        """Freeze backbone, only train heads."""
        for name, param in self.backbone.named_parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze backbone for full fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = True


# ============================================================================
# Legacy single-task model (backward compatible)
# ============================================================================
class FlowerClassifier(nn.Module):
    """Original single-task model (kept for loading old checkpoints)."""

    def __init__(self, num_classes=6, freeze_backbone=False):
        super(FlowerClassifier, self).__init__()
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.3),
            nn.Linear(256, num_classes),
        )
        self.num_classes = num_classes
        if freeze_backbone:
            self.freeze_backbone()

    def forward(self, x):
        return self.backbone(x)

    def freeze_backbone(self):
        for name, param in self.backbone.named_parameters():
            if not name.startswith("fc"):
                param.requires_grad = False

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True


# ============================================================================
# Model creation
# ============================================================================
def create_model(num_stages=6, num_health=4, freeze_backbone=False, device=None):
    """Create a multi-task model instance."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = MultiTaskFlowerClassifier(
        num_stages=num_stages, num_health=num_health,
        freeze_backbone=freeze_backbone,
    )
    model = model.to(device)

    print(f"Model created: ResNet50 Multi-Task")
    print(f"  Stage head: {num_stages} classes  |  Health head: {num_health} classes")
    print(f"  Backbone: {'frozen' if freeze_backbone else 'trainable'}")
    print(f"  Device: {device}")

    return model, device


# ============================================================================
# Save / Load
# ============================================================================
def save_model(model, path=BEST_MODEL_PATH):
    """Save model weights (supports both single-task and multi-task)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    checkpoint = {'model_state_dict': model.state_dict()}
    if isinstance(model, MultiTaskFlowerClassifier):
        checkpoint['model_type'] = 'multitask'
        checkpoint['num_stages'] = model.num_stages
        checkpoint['num_health'] = model.num_health
    else:
        checkpoint['model_type'] = 'single'
        checkpoint['num_classes'] = model.num_classes
    torch.save(checkpoint, path)
    print(f"Model saved to: {path}")


def load_model(path=BEST_MODEL_PATH, device=None, model_type='auto'):
    """
    Load model from disk. Auto-detects multi-task vs single-task checkpoint.

    Returns:
        model, device
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model weights not found: {path}\n"
            f"Please run: python models/train.py"
        )

    checkpoint = torch.load(path, map_location=device, weights_only=True)
    mtype = checkpoint.get('model_type', 'single')

    if mtype == 'multitask' or model_type == 'multitask':
        num_stages = checkpoint.get('num_stages', 6)
        num_health = checkpoint.get('num_health', 3)
        model = MultiTaskFlowerClassifier(num_stages=num_stages, num_health=num_health)
        model.load_state_dict(checkpoint['model_state_dict'])
        model_type_str = 'Multi-Task'
    else:
        num_classes = checkpoint.get('num_classes', 6)
        model = FlowerClassifier(num_classes=num_classes)
        model.load_state_dict(checkpoint['model_state_dict'])
        model_type_str = 'Single-Task'

    model = model.to(device)
    model.eval()

    print(f"Model loaded from {path}")
    print(f"  Type: {model_type_str}  |  Device: {device}")

    return model, device


# ============================================================================
# Prediction
# ============================================================================
def predict(model, image_tensor, device, original_image=None):
    """
    Run inference on a single image.

    For multi-task models, returns both stage and health predictions.
    For single-task models, only returns stage predictions.

    Returns:
        pred_class:    int (stage index)
        confidence:    float (0-1)
        top5_idx:      list of int
        top5_prob:     list of float
        is_corrected:  bool (always False)
        health_class:  int or None (health index, None for single-task)
        health_conf:   float or None
    """
    model.eval()
    image_tensor = image_tensor.to(device)

    is_multitask = isinstance(model, MultiTaskFlowerClassifier)

    with torch.no_grad():
        if is_multitask:
            stage_logits, health_logits = model(image_tensor)
            # Stage
            stage_prob = torch.softmax(stage_logits, dim=1)
            k = min(5, model.num_stages)
            top5_prob, top5_idx = torch.topk(stage_prob, k=k, dim=1)
            pred_class = top5_idx[0, 0].item()
            confidence = top5_prob[0, 0].item()
            # Health
            health_prob = torch.softmax(health_logits, dim=1)
            health_class = health_prob.argmax(dim=1).item()
            health_conf = health_prob[0, health_class].item()
        else:
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            k = min(5, model.num_classes)
            top5_prob, top5_idx = torch.topk(probabilities, k=k, dim=1)
            pred_class = top5_idx[0, 0].item()
            confidence = top5_prob[0, 0].item()
            health_class = None
            health_conf = None

    return (pred_class, confidence, top5_idx[0].tolist(), top5_prob[0].tolist(),
            False, health_class, health_conf)
