"""
Từ 1 frame webcam + landmark tới đầu vào của model (không cần camera/MediaPipe nên kiểm thử được).

    analyze_face()          : bbox hiển thị, bbox crop (sau căn chỉnh nếu bật), đặc trưng hình học
    crop_to_model_input()   : crop -> RGB -> preprocessing.preprocess_face (cùng hàm với train/evaluate)

Làm mượt bbox (EMA) do vòng lặp real-time đảm nhiệm giữa hai bước này.
"""

from dataclasses import dataclass
from typing import Optional

import numpy as np

from alignment import BBox, align_face, clip_bbox, landmark_bbox
from geometric_features import extract_geometric_features
from preprocessing import PreprocessConfig, preprocess_face


@dataclass(frozen=True)
class FaceGeometry:
    display_bbox: BBox  # bbox trên frame gốc, dùng để vẽ
    crop_frame: np.ndarray  # frame dùng để crop (đã xoay nếu cfg.align)
    crop_bbox: BBox  # bbox trên crop_frame
    features: Optional[np.ndarray]  # đặc trưng hình học chưa chuẩn hoá, None nếu không trích được
    aligned: bool


def analyze_face(
    frame_bgr: np.ndarray, landmarks: Optional[np.ndarray], cfg: PreprocessConfig
) -> Optional[FaceGeometry]:
    """Trả None nếu landmark thiếu/không hợp lệ hoặc bbox suy biến, để vòng lặp coi như không có mặt."""
    display_bbox = landmark_bbox(landmarks, frame_bgr.shape)
    if display_bbox is None:
        return None

    crop_frame, crop_landmarks, aligned = frame_bgr, landmarks, False
    if cfg.align:
        result = align_face(frame_bgr, landmarks)
        crop_frame, crop_landmarks, aligned = result.image, result.landmarks, result.applied

    crop_bbox = landmark_bbox(crop_landmarks, crop_frame.shape)
    if crop_bbox is None:
        return None
    return FaceGeometry(display_bbox, crop_frame, crop_bbox, extract_geometric_features(landmarks), aligned)


def crop_to_model_input(frame_bgr: np.ndarray, bbox, cfg: PreprocessConfig) -> Optional[np.ndarray]:
    """Crop theo bbox (được kẹp vào ảnh) và tiền xử lý thành float32 (3, H, W); None nếu crop rỗng."""
    clipped = clip_bbox(*bbox, frame_bgr.shape)
    if clipped is None:
        return None
    x1, y1, x2, y2 = clipped
    face_rgb = np.ascontiguousarray(frame_bgr[y1:y2, x1:x2, ::-1])
    return preprocess_face(face_rgb, cfg)
