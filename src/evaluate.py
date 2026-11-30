"""
Đánh giá model đã huấn luyện trên tập test_manifest.csv: accuracy, precision/recall/F1
(macro + từng lớp, phù hợp với dataset mất cân bằng lớp), confusion matrix và thời gian suy luận.

Tiền xử lý và đặc trưng hình học được lấy từ metadata trong checkpoint, nên đánh giá luôn dùng
đúng pipeline đã train (checkpoint cũ không có metadata sẽ dùng pipeline "baseline").

Chạy: python evaluate.py [--checkpoint checkpoints/best_model.pt]
"""

import argparse
import json
import os
import time
from typing import Optional

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from checkpoint_io import load_checkpoint
from config import CHECKPOINT_DIR, CLASS_LABELS, DEVICE, NUM_WORKERS, TEST_MANIFEST
from dataset import build_dataloader
from model import run_model


def predict(model, dataloader):
    """Trả (nhãn thật, nhãn dự đoán, tổng thời gian forward của model tính bằng giây)."""
    all_predictions, all_labels = [], []
    forward_seconds = 0.0
    model.eval()
    with torch.no_grad():
        for images, features, labels in dataloader:
            images, features = images.to(DEVICE), features.to(DEVICE)
            start = time.perf_counter()
            logits = run_model(model, images, features)
            forward_seconds += time.perf_counter() - start
            all_predictions.extend(logits.argmax(dim=1).cpu().tolist())
            all_labels.extend(labels.tolist())
    return np.array(all_labels), np.array(all_predictions), forward_seconds


def compute_metrics(labels, predictions) -> dict:
    """Accuracy, precision/recall/F1 (macro, weighted, từng lớp) và confusion matrix."""
    class_ids = list(range(len(CLASS_LABELS)))
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=class_ids, zero_division=0
    )
    macro = precision_recall_fscore_support(labels, predictions, labels=class_ids, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(
        labels, predictions, labels=class_ids, average="weighted", zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": {
            label: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, label in enumerate(CLASS_LABELS)
        },
        "confusion_matrix": confusion_matrix(labels, predictions, labels=class_ids).tolist(),
        "num_samples": int(len(labels)),
    }


def save_confusion_matrix_png(matrix, output_path: str, title: str = "Confusion Matrix - Facial Expression Recognition"):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    plt.figure(figsize=(8, 6))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_LABELS, yticklabels=CLASS_LABELS)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def measure_preprocess_ms(manifest_path, preprocess_cfg, feature_stats, sample_size: int = 100) -> float:
    """Thời gian trung bình (ms/ảnh) cho toàn bộ tiền xử lý của dataset (đọc ảnh + căn chỉnh + enhance)."""
    dataloader_dataset = build_dataloader(
        manifest_path, 1, shuffle=False, num_workers=0, preprocess_cfg=preprocess_cfg, feature_stats=feature_stats
    ).dataset
    count = min(sample_size, len(dataloader_dataset))
    start = time.perf_counter()
    for i in range(count):
        dataloader_dataset[i]
    return (time.perf_counter() - start) * 1000.0 / max(count, 1)


def evaluate_checkpoint(
    checkpoint_path, manifest_path=TEST_MANIFEST, batch_size=8, output_dir: Optional[str] = None
) -> dict:
    if not os.path.isfile(manifest_path):
        raise FileNotFoundError(f"Không tìm thấy manifest test: {manifest_path}")

    model, preprocess_cfg, feature_stats, _ = load_checkpoint(checkpoint_path, DEVICE)
    dataloader = build_dataloader(
        manifest_path,
        batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        preprocess_cfg=preprocess_cfg,
        feature_stats=feature_stats,
    )

    labels, predictions, forward_seconds = predict(model, dataloader)
    metrics = compute_metrics(labels, predictions)
    metrics["model_forward_ms_per_image"] = forward_seconds * 1000.0 / max(len(labels), 1)
    metrics["preprocess_ms_per_image"] = measure_preprocess_ms(manifest_path, preprocess_cfg, feature_stats)
    metrics["preprocess_config"] = preprocess_cfg.to_dict()
    metrics["use_geometric_features"] = feature_stats is not None

    output_dir = output_dir or os.path.dirname(os.path.abspath(checkpoint_path))
    os.makedirs(output_dir, exist_ok=True)
    save_confusion_matrix_png(metrics["confusion_matrix"], os.path.join(output_dir, "confusion_matrix.png"))
    with open(os.path.join(output_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    return metrics


def print_report(metrics: dict) -> None:
    print(f"{'class':<12}{'precision':>10}{'recall':>10}{'f1':>10}{'support':>10}")
    for label, values in metrics["per_class"].items():
        print(
            f"{label:<12}{values['precision']:>10.4f}{values['recall']:>10.4f}"
            f"{values['f1']:>10.4f}{values['support']:>10d}"
        )
    print(
        f"accuracy={metrics['accuracy']:.4f} macro_precision={metrics['macro_precision']:.4f} "
        f"macro_recall={metrics['macro_recall']:.4f} macro_f1={metrics['macro_f1']:.4f}"
    )
    print(
        f"model_forward={metrics['model_forward_ms_per_image']:.2f} ms/ảnh, "
        f"preprocess={metrics['preprocess_ms_per_image']:.2f} ms/ảnh"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(CHECKPOINT_DIR, "best_model.pt"))
    parser.add_argument("--manifest", default=TEST_MANIFEST)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--output-dir", default=None, help="Thư mục ghi confusion_matrix.png và test_metrics.json")
    args = parser.parse_args()

    result = evaluate_checkpoint(args.checkpoint, args.manifest, args.batch_size, args.output_dir)
    print_report(result)
