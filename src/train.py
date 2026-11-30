"""
Script huấn luyện model Facial Expression Recognition (2D-CNN, transfer learning hoặc model lai
CNN + đặc trưng hình học).

Yêu cầu trước khi chạy: đã có train_manifest.csv và val_manifest.csv trong data/processed/
(xem build_manifest_template.py). Với preset có căn chỉnh khuôn mặt hoặc --geometric cần thêm
landmark cache (python landmark_cache.py).

Chạy: python train.py [--preset baseline|enhanced] [--geometric] [--epochs N] [--checkpoint PATH]
"""

import argparse
import json
import os
import random
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

from checkpoint_io import save_checkpoint
from config import (
    BATCH_SIZE,
    CHECKPOINT_DIR,
    CLASS_LABELS,
    DEVICE,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    NUM_EPOCHS,
    NUM_WORKERS,
    PREPROCESS_PRESET,
    RANDOM_SEED,
    TRAIN_MANIFEST,
    USE_GEOMETRIC_FEATURES,
    VAL_MANIFEST,
    WEIGHT_DECAY,
)
from dataset import build_dataloader
from geometric_features import FeatureStats
from landmark_cache import LandmarkCache
from model import build_model, run_model
from preprocessing import PreprocessConfig


@dataclass
class TrainSettings:
    preprocess_preset: str = PREPROCESS_PRESET
    use_geometric_features: bool = USE_GEOMETRIC_FEATURES
    epochs: int = NUM_EPOCHS
    patience: int = EARLY_STOPPING_PATIENCE
    batch_size: int = BATCH_SIZE
    num_workers: int = NUM_WORKERS
    seed: int = RANDOM_SEED
    checkpoint_path: str = field(default_factory=lambda: os.path.join(CHECKPOINT_DIR, "best_model.pt"))
    train_manifest: str = TRAIN_MANIFEST
    val_manifest: str = VAL_MANIFEST


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _compute_class_weights(manifest_path):
    """Trọng số tỷ lệ nghịch với tần suất lớp, để CrossEntropyLoss đền bù class bị lệch
    (vd: disgust chiếm quá nhiều ảnh train sẽ bị phạt ít hơn, lớp hiếm như fear được ưu tiên hơn)."""
    manifest = pd.read_csv(manifest_path)
    counts = manifest["label"].value_counts()
    weights = [len(manifest) / (len(CLASS_LABELS) * counts.get(label, 1)) for label in CLASS_LABELS]
    return torch.tensor(weights, dtype=torch.float32)


def _run_one_epoch(model, dataloader, criterion, optimizer=None):
    is_training = optimizer is not None
    model.train() if is_training else model.eval()

    total_loss = 0.0
    total_samples = 0
    all_predictions, all_labels = [], []

    with torch.set_grad_enabled(is_training):
        for images, features, labels in dataloader:
            images, features, labels = images.to(DEVICE), features.to(DEVICE), labels.to(DEVICE)

            if is_training:
                optimizer.zero_grad()

            logits = run_model(model, images, features)
            loss = criterion(logits, labels)

            if is_training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(total_samples, 1)
    accuracy = float(np.mean(np.array(all_predictions) == np.array(all_labels))) if all_labels else 0.0
    macro_f1 = float(f1_score(all_labels, all_predictions, average="macro", zero_division=0)) if all_labels else 0.0
    return avg_loss, accuracy, macro_f1


def train_model(settings: TrainSettings) -> dict:
    """Huấn luyện và lưu checkpoint tốt nhất (val_loss thấp nhất). Trả về tóm tắt + lịch sử từng epoch."""
    if not os.path.isfile(settings.train_manifest) or not os.path.isfile(settings.val_manifest):
        raise FileNotFoundError(
            "Không tìm thấy train_manifest.csv / val_manifest.csv trong data/processed/. "
            "Chạy build_manifest_template.py để tạo manifest từ dataset gốc."
        )

    set_seed(settings.seed)
    preprocess_cfg = PreprocessConfig.from_preset(settings.preprocess_preset)

    landmark_cache: Optional[LandmarkCache] = None
    feature_stats: Optional[FeatureStats] = None
    if preprocess_cfg.align or settings.use_geometric_features:
        landmark_cache = LandmarkCache()
    if settings.use_geometric_features:
        # Chỉ fit trên tập train để không rò rỉ thống kê của val/test.
        train_paths = pd.read_csv(settings.train_manifest)["image_path"]
        feature_stats = FeatureStats.fit(landmark_cache.valid_features(train_paths))

    loader_kwargs = dict(
        num_workers=settings.num_workers,
        preprocess_cfg=preprocess_cfg,
        landmark_cache=landmark_cache,
        feature_stats=feature_stats,
    )
    train_loader = build_dataloader(
        settings.train_manifest, settings.batch_size, shuffle=True, augment=True, seed=settings.seed, **loader_kwargs
    )
    val_loader = build_dataloader(settings.val_manifest, settings.batch_size, shuffle=False, **loader_kwargs)

    model = build_model(use_geometric_features=settings.use_geometric_features).to(DEVICE)
    class_weights = _compute_class_weights(settings.train_manifest).to(DEVICE)
    print("Class weights (theo thứ tự CLASS_LABELS):", class_weights.tolist())
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    best = {"val_loss": float("inf"), "epoch": 0, "val_acc": 0.0, "val_macro_f1": 0.0}
    history = []
    epochs_without_improvement = 0

    for epoch in range(1, settings.epochs + 1):
        start_time = time.time()
        train_loss, train_acc, train_f1 = _run_one_epoch(model, train_loader, criterion, optimizer)
        val_loss, val_acc, val_f1 = _run_one_epoch(model, val_loader, criterion, optimizer=None)
        scheduler.step(val_loss)
        elapsed = time.time() - start_time
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_acc": train_acc,
                "train_macro_f1": train_f1,
                "val_loss": val_loss,
                "val_acc": val_acc,
                "val_macro_f1": val_f1,
                "seconds": elapsed,
            }
        )

        print(
            f"[Epoch {epoch:03d}/{settings.epochs}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_macro_f1={val_f1:.4f} | "
            f"{elapsed:.1f}s"
        )

        if val_loss < best["val_loss"]:
            best = {"val_loss": val_loss, "epoch": epoch, "val_acc": val_acc, "val_macro_f1": val_f1}
            epochs_without_improvement = 0
            save_checkpoint(
                settings.checkpoint_path, model, preprocess_cfg, feature_stats,
                epoch=epoch, val_loss=val_loss, val_acc=val_acc, val_macro_f1=val_f1,
            )
            print(f"  -> Lưu checkpoint tốt nhất tại {settings.checkpoint_path}")
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= settings.patience:
                print(f"Dừng sớm sau {epoch} epoch (không cải thiện val_loss trong {settings.patience} epoch).")
                break

    print("Huấn luyện hoàn tất. Best val_loss:", best["val_loss"])
    summary = {"settings": {k: v for k, v in settings.__dict__.items()}, "best": best, "history": history}
    history_path = os.path.join(os.path.dirname(os.path.abspath(settings.checkpoint_path)), "training_history.json")
    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default=PREPROCESS_PRESET, help="Preset tiền xử lý trong config.PREPROCESS_PRESETS")
    parser.add_argument("--geometric", action="store_true", default=USE_GEOMETRIC_FEATURES,
                        help="Dùng model lai CNN + đặc trưng hình học")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--patience", type=int, default=EARLY_STOPPING_PATIENCE)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument("--checkpoint", default=os.path.join(CHECKPOINT_DIR, "best_model.pt"))
    args = parser.parse_args()

    train_model(
        TrainSettings(
            preprocess_preset=args.preset,
            use_geometric_features=args.geometric,
            epochs=args.epochs,
            patience=args.patience,
            seed=args.seed,
            checkpoint_path=args.checkpoint,
        )
    )


if __name__ == "__main__":
    main()
