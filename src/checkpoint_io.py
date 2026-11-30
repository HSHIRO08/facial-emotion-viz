"""
Lưu/nạp checkpoint kèm metadata tiền xử lý để suy luận luôn dùng đúng pipeline đã train.

Checkpoint cũ (chỉ có model_state_dict) được nạp như pipeline "baseline", không dùng đặc trưng hình học.
"""

import os
from typing import Optional, Tuple

import torch

from geometric_features import FeatureStats
from model import build_model
from preprocessing import PreprocessConfig


def save_checkpoint(
    path: str,
    model,
    preprocess_cfg: PreprocessConfig,
    feature_stats: Optional[FeatureStats],
    **extra,
) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "preprocess_config": preprocess_cfg.to_dict(),
            "use_geometric_features": feature_stats is not None,
            "feature_stats": feature_stats.to_dict() if feature_stats is not None else None,
            **extra,
        },
        path,
    )


def load_checkpoint(path: str, device) -> Tuple[torch.nn.Module, PreprocessConfig, Optional[FeatureStats], dict]:
    """Trả (model ở chế độ eval, cấu hình tiền xử lý, FeatureStats hoặc None, toàn bộ checkpoint dict)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Không tìm thấy checkpoint tại {path}. Hãy chạy train.py trước.")

    checkpoint = torch.load(path, map_location=device)
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint {path} thiếu khoá 'model_state_dict'.")

    preprocess_cfg = (
        PreprocessConfig.from_dict(checkpoint["preprocess_config"])
        if "preprocess_config" in checkpoint
        else PreprocessConfig.from_preset("baseline")
    )
    feature_stats = (
        FeatureStats.from_dict(checkpoint["feature_stats"]) if checkpoint.get("use_geometric_features") else None
    )

    model = build_model(use_geometric_features=feature_stats is not None).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, preprocess_cfg, feature_stats, checkpoint
