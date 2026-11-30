"""
Dataset cho bài toán Macro-Expression Recognition dựa trên ảnh khuôn mặt tĩnh.

Dataset được mô tả qua file "manifest" CSV với các cột:
    image_path  : đường dẫn tới 1 ảnh khuôn mặt đã crop sẵn (tương đối PROJECT_ROOT hoặc tuyệt đối)
    label       : nhãn cảm xúc (phải nằm trong config.CLASS_LABELS)

Mỗi mẫu trả về (ảnh CHW float32, vector đặc trưng hình học, nhãn). Khi không dùng đặc trưng hình học,
vector đặc trưng có độ dài 0. Mọi bước tiền xử lý đều dùng các hàm trong preprocessing.py để khớp
đúng với suy luận real-time.

Xem build_manifest_template.py để biết cách tạo manifest từ data/raw/<label>/*.jpg.
"""

from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from alignment import rotate_image, rotation_matrix
from config import CLASS_LABELS, IMAGE_SIZE, LABEL_TO_IDX, MAX_ALIGN_ROLL_DEGREES
from geometric_features import FeatureStats
from image_io import imread_unicode, resolve_image_path
from landmark_cache import LandmarkCache
from preprocessing import PreprocessConfig, enhance_face, normalize_face, resize_face, to_chw_float


def _augment_image(image):
    """Random flip + xoay nhẹ + đổi độ sáng, tăng đa dạng dữ liệu cho các lớp ít ảnh."""
    if np.random.rand() < 0.5:
        image = np.fliplr(image)

    if np.random.rand() < 0.5:
        angle = np.random.uniform(-15, 15)
        height, width = image.shape[:2]
        rotation_matrix_ = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
        image = cv2.warpAffine(image, rotation_matrix_, (width, height), borderMode=cv2.BORDER_REFLECT)

    if np.random.rand() < 0.5:
        brightness_factor = np.random.uniform(0.8, 1.2)
        image = np.clip(image.astype(np.float32) * brightness_factor, 0, 255).astype(np.uint8)

    return np.ascontiguousarray(image)


class FacialExpressionDataset(Dataset):
    """Đọc manifest CSV, trả về (tensor ảnh, đặc trưng hình học, nhãn) cho mỗi ảnh khuôn mặt."""

    def __init__(
        self,
        manifest_path,
        image_size=IMAGE_SIZE,
        augment=False,
        preprocess_cfg: Optional[PreprocessConfig] = None,
        landmark_cache: Optional[LandmarkCache] = None,
        feature_stats: Optional[FeatureStats] = None,
    ):
        self.manifest = pd.read_csv(manifest_path)
        required_columns = {"image_path", "label"}
        missing = required_columns - set(self.manifest.columns)
        if missing:
            raise ValueError(f"Manifest thiếu cột bắt buộc: {missing}")

        unknown_labels = set(self.manifest["label"].unique()) - set(CLASS_LABELS)
        if unknown_labels:
            raise ValueError(f"Manifest chứa nhãn không nằm trong config.CLASS_LABELS: {unknown_labels}")

        self.image_size = image_size
        self.augment = augment
        self.preprocess_cfg = preprocess_cfg if preprocess_cfg is not None else PreprocessConfig.from_preset()
        self.feature_stats = feature_stats
        needs_cache = self.preprocess_cfg.align or feature_stats is not None
        self.landmark_cache = landmark_cache if landmark_cache is not None or not needs_cache else LandmarkCache()

    def __len__(self):
        return len(self.manifest)

    @property
    def uses_features(self) -> bool:
        return self.feature_stats is not None

    @staticmethod
    def _align_with_cache(image_bgr: np.ndarray, info) -> np.ndarray:
        """Xoay ảnh theo góc/tâm mắt đã cache; giữ nguyên ảnh nếu thiếu landmark hoặc góc bất thường."""
        if info is None or abs(info.roll_degrees) > MAX_ALIGN_ROLL_DEGREES:
            return image_bgr
        return rotate_image(image_bgr, rotation_matrix(info.eye_center_xy, info.roll_degrees))

    def __getitem__(self, index):
        row = self.manifest.iloc[index]
        image_path = row["image_path"]

        image = imread_unicode(resolve_image_path(image_path))
        if image is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")

        info = self.landmark_cache.get(image_path) if self.landmark_cache is not None else None
        if self.preprocess_cfg.align:
            image = self._align_with_cache(image, info)

        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = resize_face(image, self.image_size)
        if self.augment:
            image = _augment_image(image)
        image = enhance_face(image, self.preprocess_cfg)
        tensor = torch.from_numpy(to_chw_float(normalize_face(image)))

        if self.feature_stats is not None:
            features = torch.from_numpy(self.feature_stats.transform(info.features if info is not None else None))
        else:
            features = torch.zeros(0, dtype=torch.float32)

        return tensor, features, LABEL_TO_IDX[row["label"]]


def build_dataloader(
    manifest_path,
    batch_size,
    shuffle,
    num_workers,
    augment=False,
    preprocess_cfg: Optional[PreprocessConfig] = None,
    landmark_cache: Optional[LandmarkCache] = None,
    feature_stats: Optional[FeatureStats] = None,
    seed: Optional[int] = None,
):
    from torch.utils.data import DataLoader

    dataset = FacialExpressionDataset(
        manifest_path,
        augment=augment,
        preprocess_cfg=preprocess_cfg,
        landmark_cache=landmark_cache,
        feature_stats=feature_stats,
    )
    generator = torch.Generator().manual_seed(seed) if seed is not None else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        generator=generator,
    )

