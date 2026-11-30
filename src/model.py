"""
Kiến trúc cho Macro-Expression Recognition trên ảnh khuôn mặt tĩnh.

Hỗ trợ 2 chế độ (xem config.USE_TRANSFER_LEARNING):
    - False: FacialExpressionCNN tự thiết kế, học from scratch.
    - True : backbone ResNet18/MobileNetV2 pretrain trên ImageNet (torchvision), thay
      lớp FC cuối bằng classifier NUM_CLASSES lớp — khuyến nghị khi dataset nhỏ.
"""

import torch
import torch.nn as nn

from config import (
    BACKBONE_NAME,
    FREEZE_BACKBONE,
    GEOMETRIC_HIDDEN_DIM,
    NUM_CLASSES,
    USE_GEOMETRIC_FEATURES,
    USE_TRANSFER_LEARNING,
)
from geometric_features import FEATURE_VECTOR_SIZE


def _conv_block(in_channels, out_channels):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(kernel_size=2),
    )


class FacialExpressionCNN(nn.Module):
    """4 khối Conv2D+BN+ReLU+MaxPool, sau đó global average pool + fully-connected classifier."""

    def __init__(self, num_classes=NUM_CLASSES, in_channels=3, dropout=0.5):
        super().__init__()
        self.features = nn.Sequential(
            _conv_block(in_channels, 32),
            _conv_block(32, 64),
            _conv_block(64, 128),
            _conv_block(128, 256),
        )
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        # x: (B, C, H, W)
        x = self.features(x)
        x = self.global_pool(x).flatten(1)
        logits = self.classifier(x)
        return logits


def _build_transfer_learning_model(num_classes=NUM_CLASSES, backbone_name=BACKBONE_NAME, freeze_backbone=FREEZE_BACKBONE):
    import torchvision.models as tv_models

    if backbone_name == "resnet18":
        model = tv_models.resnet18(weights=tv_models.ResNet18_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(model.fc.in_features, num_classes),
        )
    elif backbone_name == "mobilenet_v2":
        model = tv_models.mobilenet_v2(weights=tv_models.MobileNet_V2_Weights.IMAGENET1K_V1)
        if freeze_backbone:
            for param in model.parameters():
                param.requires_grad = False
        model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(model.last_channel, num_classes),
        )
    else:
        raise ValueError(f"Backbone không được hỗ trợ: {backbone_name}")

    return model


class HybridEmotionNet(nn.Module):
    """CNN/backbone + nhánh MLP cho đặc trưng hình học, nối (concat) trước classifier cuối.

    Đầu vào: ảnh (B, C, H, W) và vector đặc trưng đã chuẩn hoá (B, FEATURE_VECTOR_SIZE) gồm cờ hợp lệ.
    Không ảnh hưởng tới model thuần ảnh: build_model(use_geometric_features=False) trả kiến trúc gốc,
    nên checkpoint cũ vẫn nạp được.
    """

    uses_features = True

    def __init__(self, backbone, embedding_dim, num_classes=NUM_CLASSES, feature_dim=FEATURE_VECTOR_SIZE,
                 hidden_dim=GEOMETRIC_HIDDEN_DIM, dropout=0.5):
        super().__init__()
        self.backbone = backbone
        self.feature_mlp = nn.Sequential(nn.Linear(feature_dim, hidden_dim), nn.ReLU(inplace=True))
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(embedding_dim + hidden_dim, num_classes))

    def forward(self, images, features):
        embedding = self.backbone(images).flatten(1)
        return self.classifier(torch.cat([embedding, self.feature_mlp(features)], dim=1))


def _strip_classifier_head(model):
    """Bỏ lớp phân loại cuối của model ảnh, trả về (model xuất embedding, kích thước embedding)."""
    if hasattr(model, "fc"):  # ResNet
        embedding_dim = model.fc[1].in_features
        model.fc = nn.Identity()
    elif isinstance(model, FacialExpressionCNN):
        embedding_dim = model.classifier[-1].in_features
        model.classifier[-1] = nn.Identity()
    else:  # MobileNetV2
        embedding_dim = model.classifier[1].in_features
        model.classifier = nn.Identity()
    return model, embedding_dim


def build_model(use_geometric_features=USE_GEOMETRIC_FEATURES):
    image_model = _build_transfer_learning_model() if USE_TRANSFER_LEARNING else FacialExpressionCNN()
    if not use_geometric_features:
        return image_model
    backbone, embedding_dim = _strip_classifier_head(image_model)
    return HybridEmotionNet(backbone, embedding_dim)


def run_model(model, images, features=None):
    """Gọi forward đúng chữ ký: model lai nhận thêm đặc trưng hình học, model thuần ảnh thì bỏ qua."""
    if getattr(model, "uses_features", False):
        if features is None:
            raise ValueError("Model lai CNN + đặc trưng hình học yêu cầu tham số features.")
        return model(images, features)
    return model(images)


if __name__ == "__main__":
    model = build_model()
    dummy_input = torch.randn(2, 3, 112, 112)  # (B, C, H, W)
    output = model(dummy_input)
    print("Output shape:", output.shape)  # kỳ vọng: (2, NUM_CLASSES)

