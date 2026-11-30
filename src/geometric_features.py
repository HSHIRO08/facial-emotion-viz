"""
Đặc trưng hình học có thể diễn giải được, tính từ landmark MediaPipe FaceMesh (toạ độ pixel).

Mọi đặc trưng đều không có thứ nguyên (chia cho chiều cao khuôn mặt hoặc khoảng cách hai mắt)
nên ít phụ thuộc khoảng cách tới camera, và bất biến với phép xoay/lật ngang (đã lấy trung bình
hai bên trái/phải), nhờ đó tương thích với alignment và augmentation của pipeline.

Định dạng: vector float32 độ dài NUM_GEOMETRIC_FEATURES theo thứ tự GEOMETRIC_FEATURE_NAMES.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from alignment import validate_landmarks

# Chỉ số landmark (MediaPipe FaceMesh).
_R_EYE_OUTER, _R_EYE_INNER, _R_EYE_UPPER, _R_EYE_LOWER = 33, 133, 159, 145
_L_EYE_OUTER, _L_EYE_INNER, _L_EYE_UPPER, _L_EYE_LOWER = 263, 362, 386, 374
_R_EAR_PAIRS = ((160, 144), (158, 153))
_L_EAR_PAIRS = ((385, 380), (387, 373))
_MOUTH_CORNER_A, _MOUTH_CORNER_B = 61, 291
_LIP_INNER_UPPER, _LIP_INNER_LOWER = 13, 14
_LIP_OUTER_UPPER, _LIP_OUTER_LOWER = 0, 17
_R_BROW_OUTER, _R_BROW_TOP, _R_BROW_INNER = 70, 105, 107
_L_BROW_OUTER, _L_BROW_TOP, _L_BROW_INNER = 300, 334, 336
_FOREHEAD, _CHIN, _NOSE_TIP = 10, 152, 1

GEOMETRIC_FEATURE_NAMES = (
    "eye_aspect_ratio_mean",  # độ mở mắt trung bình (EAR)
    "eye_aspect_ratio_asymmetry",  # |EAR phải - EAR trái|
    "mouth_aspect_ratio_inner",  # độ mở miệng trong / chiều rộng miệng
    "mouth_width_to_interocular",  # chiều rộng miệng / khoảng cách hai khoé mắt ngoài
    "mouth_outer_height_to_face_height",  # độ mở miệng ngoài / chiều cao mặt
    "mouth_corner_lift",  # khoé miệng so với tâm môi theo trục dọc mặt (dương = cười)
    "brow_eye_gap_mean",  # khoảng cách lông mày - mi trên / chiều cao mặt
    "brow_eye_gap_asymmetry",  # chênh lệch hai bên của khoảng trên
    "inner_brow_distance_to_interocular",  # khoảng cách hai đầu trong lông mày
    "brow_slope",  # (đuôi mày - đầu mày) theo trục dọc / khoảng cách mắt; âm = đầu mày nhướng lên
    "eye_width_to_interocular",  # chiều rộng mắt / khoảng cách hai khoé mắt ngoài
    "nose_to_mouth_ratio",  # mũi - môi trên / chiều cao mặt
    "mouth_to_chin_ratio",  # môi dưới - cằm / chiều cao mặt
)
NUM_GEOMETRIC_FEATURES = len(GEOMETRIC_FEATURE_NAMES)

_EPS = 1e-6


def _dist(landmarks: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(landmarks[a] - landmarks[b]))


def extract_geometric_features(landmarks: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Tính vector đặc trưng; trả None nếu landmark không hợp lệ hoặc khuôn mặt suy biến."""
    if not validate_landmarks(landmarks):
        return None

    face_height = _dist(landmarks, _FOREHEAD, _CHIN)
    interocular = _dist(landmarks, _R_EYE_OUTER, _L_EYE_OUTER)
    mouth_width = _dist(landmarks, _MOUTH_CORNER_A, _MOUTH_CORNER_B)
    r_eye_width = _dist(landmarks, _R_EYE_OUTER, _R_EYE_INNER)
    l_eye_width = _dist(landmarks, _L_EYE_OUTER, _L_EYE_INNER)
    if min(face_height, interocular, mouth_width, r_eye_width, l_eye_width) < _EPS:
        return None

    up_axis = (landmarks[_FOREHEAD] - landmarks[_CHIN]) / face_height  # hướng từ cằm lên trán

    def up(index: int) -> float:
        return float(np.dot(landmarks[index], up_axis))

    ear_right = sum(_dist(landmarks, a, b) for a, b in _R_EAR_PAIRS) / (2.0 * r_eye_width)
    ear_left = sum(_dist(landmarks, a, b) for a, b in _L_EAR_PAIRS) / (2.0 * l_eye_width)

    lip_center_up = (up(_LIP_INNER_UPPER) + up(_LIP_INNER_LOWER)) / 2.0
    corners_up = (up(_MOUTH_CORNER_A) + up(_MOUTH_CORNER_B)) / 2.0

    gap_right = _dist(landmarks, _R_BROW_TOP, _R_EYE_UPPER) / face_height
    gap_left = _dist(landmarks, _L_BROW_TOP, _L_EYE_UPPER) / face_height
    slope_right = up(_R_BROW_OUTER) - up(_R_BROW_INNER)
    slope_left = up(_L_BROW_OUTER) - up(_L_BROW_INNER)

    features = np.array(
        [
            (ear_right + ear_left) / 2.0,
            abs(ear_right - ear_left),
            _dist(landmarks, _LIP_INNER_UPPER, _LIP_INNER_LOWER) / mouth_width,
            mouth_width / interocular,
            _dist(landmarks, _LIP_OUTER_UPPER, _LIP_OUTER_LOWER) / face_height,
            (corners_up - lip_center_up) / mouth_width,
            (gap_right + gap_left) / 2.0,
            abs(gap_right - gap_left),
            _dist(landmarks, _R_BROW_INNER, _L_BROW_INNER) / interocular,
            (slope_right + slope_left) / 2.0 / interocular,
            (r_eye_width + l_eye_width) / 2.0 / interocular,
            _dist(landmarks, _NOSE_TIP, _LIP_INNER_UPPER) / face_height,
            _dist(landmarks, _LIP_INNER_LOWER, _CHIN) / face_height,
        ],
        dtype=np.float32,
    )
    return features if np.all(np.isfinite(features)) else None


def standardize_features(
    features: Optional[np.ndarray], mean: np.ndarray, std: np.ndarray
) -> np.ndarray:
    """Chuẩn hoá z-score và thêm cờ hợp lệ ở cuối: vector độ dài NUM_GEOMETRIC_FEATURES + 1.

    Khi không trích được đặc trưng (features=None), phần đặc trưng = 0 (tức giá trị trung bình)
    và cờ hợp lệ = 0 để model biết đầu vào này thiếu.
    """
    output = np.zeros(NUM_GEOMETRIC_FEATURES + 1, dtype=np.float32)
    if features is None:
        return output
    output[:NUM_GEOMETRIC_FEATURES] = (features - mean) / np.maximum(std, _EPS)
    output[NUM_GEOMETRIC_FEATURES] = 1.0
    return output


FEATURE_VECTOR_SIZE = NUM_GEOMETRIC_FEATURES + 1  # đặc trưng đã chuẩn hoá + cờ hợp lệ


@dataclass(frozen=True)
class FeatureStats:
    """Mean/std tính CHỈ trên tập train (tránh rò rỉ), lưu trong checkpoint để dùng lại khi suy luận."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, features: np.ndarray) -> "FeatureStats":
        if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] != NUM_GEOMETRIC_FEATURES:
            raise ValueError(f"Cần ma trận (M>0, {NUM_GEOMETRIC_FEATURES}), nhận được shape={features.shape}")
        return cls(features.mean(axis=0).astype(np.float32), features.std(axis=0).astype(np.float32))

    def transform(self, features: Optional[np.ndarray]) -> np.ndarray:
        return standardize_features(features, self.mean, self.std)

    def to_dict(self) -> dict:
        return {"mean": self.mean.tolist(), "std": self.std.tolist(), "names": list(GEOMETRIC_FEATURE_NAMES)}

    @classmethod
    def from_dict(cls, values: dict) -> "FeatureStats":
        if list(values.get("names", [])) != list(GEOMETRIC_FEATURE_NAMES):
            raise ValueError("Checkpoint dùng bộ đặc trưng hình học khác với phiên bản hiện tại.")
        return cls(np.array(values["mean"], dtype=np.float32), np.array(values["std"], dtype=np.float32))
