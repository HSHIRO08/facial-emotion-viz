"""
Căn chỉnh khuôn mặt dựa trên toạ độ landmark mắt, và tính bounding box an toàn.

Không phụ thuộc mediapipe: landmark được truyền vào dưới dạng mảng numpy (N, 2) toạ độ pixel
(xem landmarks_to_array) nên có thể kiểm thử bằng dữ liệu tổng hợp.

Quy ước góc: ảnh có trục y hướng xuống. roll = atan2(dy, dx) của vector từ mắt "phải" của người
(bên trái ảnh) sang mắt "trái" (bên phải ảnh). Xoay ảnh quanh tâm hai mắt bằng cv2.getRotationMatrix2D
với đúng góc roll sẽ đưa đường nối hai mắt về nằm ngang.
"""

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from config import (
    FACE_BBOX_BOTTOM_MARGIN_RATIO,
    FACE_BBOX_SIDE_MARGIN_RATIO,
    FACE_BBOX_TOP_MARGIN_RATIO,
    MAX_ALIGN_ROLL_DEGREES,
)

# Chỉ số landmark MediaPipe FaceMesh (468 điểm đầu; 10 điểm tròng mắt phía sau không dùng).
RIGHT_EYE_CORNERS = (33, 133)  # mắt phải của người (bên trái ảnh): khoé ngoài, khoé trong
LEFT_EYE_CORNERS = (362, 263)  # mắt trái của người (bên phải ảnh): khoé trong, khoé ngoài
MIN_LANDMARKS = 468
MIN_EYE_DISTANCE_PX = 4.0
MIN_BBOX_SIZE_PX = 8

BBox = Tuple[int, int, int, int]


@dataclass(frozen=True)
class AlignmentResult:
    image: np.ndarray
    landmarks: Optional[np.ndarray]
    roll_degrees: float
    applied: bool


def landmarks_to_array(face_landmarks: Sequence, frame_shape: Sequence[int]) -> np.ndarray:
    """list NormalizedLandmark (.x, .y theo 0..1) -> mảng float32 (N, 2) toạ độ pixel (x, y)."""
    height, width = frame_shape[0], frame_shape[1]
    return np.array([(lm.x * width, lm.y * height) for lm in face_landmarks], dtype=np.float32)


def validate_landmarks(landmarks: Optional[np.ndarray]) -> bool:
    """True nếu landmark đủ số điểm, đúng shape và toàn giá trị hữu hạn."""
    return (
        landmarks is not None
        and landmarks.ndim == 2
        and landmarks.shape[1] == 2
        and landmarks.shape[0] >= MIN_LANDMARKS
        and bool(np.all(np.isfinite(landmarks)))
    )


def eye_centers(landmarks: Optional[np.ndarray]) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Tâm mắt phải và mắt trái (trung điểm hai khoé mắt) hoặc None nếu landmark không hợp lệ/suy biến."""
    if not validate_landmarks(landmarks):
        return None
    right = landmarks[list(RIGHT_EYE_CORNERS)].mean(axis=0)
    left = landmarks[list(LEFT_EYE_CORNERS)].mean(axis=0)
    if float(np.linalg.norm(left - right)) < MIN_EYE_DISTANCE_PX:
        return None
    return right, left


def estimate_roll_degrees(landmarks: Optional[np.ndarray]) -> Optional[float]:
    """Góc nghiêng (độ) của đường nối hai mắt, hoặc None nếu không ước lượng được."""
    centers = eye_centers(landmarks)
    if centers is None:
        return None
    right, left = centers
    dx, dy = float(left[0] - right[0]), float(left[1] - right[1])
    return float(np.degrees(np.arctan2(dy, dx)))


def rotation_matrix(center_xy: Sequence[float], roll_degrees: float) -> np.ndarray:
    return cv2.getRotationMatrix2D((float(center_xy[0]), float(center_xy[1])), roll_degrees, 1.0)


def rotate_points(points: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Áp dụng ma trận affine 2x3 lên mảng điểm (N, 2)."""
    ones = np.ones((points.shape[0], 1), dtype=np.float32)
    return (np.hstack([points.astype(np.float32), ones]) @ matrix.T.astype(np.float32)).astype(np.float32)


def rotate_image(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    height, width = image.shape[:2]
    return cv2.warpAffine(image, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def align_face(
    image: np.ndarray,
    landmarks: Optional[np.ndarray],
    max_roll_degrees: float = MAX_ALIGN_ROLL_DEGREES,
) -> AlignmentResult:
    """Xoay ảnh quanh tâm hai mắt để đường nối hai mắt nằm ngang, đồng thời xoay landmark theo.

    Trả ảnh/landmark gốc (applied=False) khi landmark thiếu/suy biến hoặc góc vượt max_roll_degrees
    (thường là landmark sai), để pipeline không bao giờ crash vì căn chỉnh.
    """
    roll = estimate_roll_degrees(landmarks)
    if roll is None or abs(roll) > max_roll_degrees:
        return AlignmentResult(image, landmarks, 0.0 if roll is None else roll, False)

    right, left = eye_centers(landmarks)
    matrix = rotation_matrix((right + left) / 2.0, roll)
    return AlignmentResult(rotate_image(image, matrix), rotate_points(landmarks, matrix), roll, True)


def clip_bbox(x1: float, y1: float, x2: float, y2: float, frame_shape: Sequence[int]) -> Optional[BBox]:
    """Kẹp bbox vào trong ảnh; trả None nếu bbox sau khi kẹp rỗng hoặc nhỏ hơn MIN_BBOX_SIZE_PX."""
    height, width = frame_shape[0], frame_shape[1]
    x1, y1 = max(int(x1), 0), max(int(y1), 0)
    x2, y2 = min(int(x2), width), min(int(y2), height)
    if x2 - x1 < MIN_BBOX_SIZE_PX or y2 - y1 < MIN_BBOX_SIZE_PX:
        return None
    return x1, y1, x2, y2


def landmark_bbox(
    landmarks: Optional[np.ndarray],
    frame_shape: Sequence[int],
    top_margin_ratio: float = FACE_BBOX_TOP_MARGIN_RATIO,
    bottom_margin_ratio: float = FACE_BBOX_BOTTOM_MARGIN_RATIO,
    side_margin_ratio: float = FACE_BBOX_SIDE_MARGIN_RATIO,
) -> Optional[BBox]:
    """Bbox bao quanh landmark cộng margin (không đối xứng), luôn nằm trong ảnh hoặc None nếu không hợp lệ."""
    if not validate_landmarks(landmarks):
        return None
    x1, y1 = landmarks.min(axis=0)
    x2, y2 = landmarks.max(axis=0)
    box_w, box_h = x2 - x1, y2 - y1
    return clip_bbox(
        x1 - box_w * side_margin_ratio,
        y1 - box_h * top_margin_ratio,
        x2 + box_w * side_margin_ratio,
        y2 + box_h * bottom_margin_ratio,
        frame_shape,
    )
