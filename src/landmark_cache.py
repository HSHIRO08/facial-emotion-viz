"""
Cache landmark cho dataset ảnh tĩnh: chạy MediaPipe FaceLandmarker một lần cho mọi ảnh trong
các manifest, lưu góc nghiêng (roll), tâm hai mắt và đặc trưng hình học vào một file .npz.

Cache cho phép dataset.py căn chỉnh khuôn mặt và cấp đặc trưng hình học khi train/evaluate mà
không phải chạy MediaPipe lại ở mỗi epoch. File cache là artefact sinh ra, không commit.

Chạy: python landmark_cache.py [--manifests train val test]
"""

import argparse
import os
from dataclasses import dataclass
from typing import Dict, Iterable, Optional

import cv2
import numpy as np
import pandas as pd

from alignment import estimate_roll_degrees, eye_centers, validate_landmarks
from config import LANDMARK_CACHE_PAD_RATIO, LANDMARK_CACHE_PATH, PROCESSED_DIR
from geometric_features import NUM_GEOMETRIC_FEATURES, extract_geometric_features
from image_io import imread_unicode, manifest_key, resolve_image_path


@dataclass(frozen=True)
class LandmarkInfo:
    roll_degrees: float
    eye_center_xy: np.ndarray  # toạ độ pixel trong ảnh gốc (chưa đệm viền)
    features: np.ndarray  # (NUM_GEOMETRIC_FEATURES,) chưa chuẩn hoá


class LandmarkCache:
    """Đọc cache .npz; get() trả None nếu ảnh không có/không phát hiện được khuôn mặt."""

    def __init__(self, path: str = LANDMARK_CACHE_PATH):
        if not os.path.isfile(path):
            raise FileNotFoundError(
                f"Không tìm thấy landmark cache: {path}. Hãy chạy `python landmark_cache.py` trước "
                "(cần khi dùng căn chỉnh khuôn mặt hoặc đặc trưng hình học trên dataset)."
            )
        data = np.load(path, allow_pickle=False)
        self._index: Dict[str, int] = {str(key): i for i, key in enumerate(data["keys"])}
        self._valid = data["valid"]
        self._roll = data["roll"]
        self._center = data["center"]
        self._features = data["features"]

    def __len__(self) -> int:
        return len(self._index)

    def get(self, image_path: str) -> Optional[LandmarkInfo]:
        i = self._index.get(manifest_key(image_path))
        if i is None or not self._valid[i]:
            return None
        return LandmarkInfo(float(self._roll[i]), self._center[i], self._features[i])

    def valid_features(self, image_paths: Iterable[str]) -> np.ndarray:
        """Ma trận (M, F) đặc trưng của các ảnh có landmark hợp lệ (dùng tính mean/std trên tập train)."""
        rows = []
        for path in image_paths:
            info = self.get(path)
            if info is not None:
                rows.append(info.features)
        return np.stack(rows) if rows else np.zeros((0, NUM_GEOMETRIC_FEATURES), dtype=np.float32)


def _analyze_image(landmarker, detect_fn, image_bgr: np.ndarray):
    """Trả (roll, eye_center_xy, features) hoặc None. Đệm viền ảnh crop sẵn để detector dễ bắt mặt."""
    pad = int(round(max(image_bgr.shape[:2]) * LANDMARK_CACHE_PAD_RATIO))
    padded = cv2.copyMakeBorder(image_bgr, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=(127, 127, 127))
    face = detect_fn(landmarker, padded)
    if face is None:
        return None
    landmarks = np.array([(lm.x * padded.shape[1], lm.y * padded.shape[0]) for lm in face], dtype=np.float32)
    if not validate_landmarks(landmarks):
        return None
    roll = estimate_roll_degrees(landmarks)
    centers = eye_centers(landmarks)
    features = extract_geometric_features(landmarks)
    if roll is None or centers is None or features is None:
        return None
    center = (centers[0] + centers[1]) / 2.0 - pad
    return roll, center, features


def build_cache(image_paths: Iterable[str], output_path: str = LANDMARK_CACHE_PATH) -> dict:
    # Import muộn: tránh nạp mediapipe khi chỉ đọc cache (vd. trong test hoặc evaluate).
    from mediapipe.tasks.python import vision

    from face_landmarks import create_face_landmarker, detect_landmarks_image

    unique = sorted({manifest_key(p) for p in image_paths})
    keys, valid, roll, center, features = [], [], [], [], []
    with create_face_landmarker(vision.RunningMode.IMAGE) as landmarker:
        for n, key in enumerate(unique, start=1):
            image = imread_unicode(resolve_image_path(key))
            if image is None:
                raise FileNotFoundError(f"Không đọc được ảnh: {key}")
            analysis = _analyze_image(landmarker, detect_landmarks_image, image)
            keys.append(key)
            valid.append(analysis is not None)
            if analysis is None:
                roll.append(0.0)
                center.append((0.0, 0.0))
                features.append(np.zeros(NUM_GEOMETRIC_FEATURES, dtype=np.float32))
            else:
                roll.append(analysis[0])
                center.append(tuple(analysis[1]))
                features.append(analysis[2])
            if n % 500 == 0 or n == len(unique):
                print(f"  [{n}/{len(unique)}] landmark hợp lệ: {int(np.sum(valid))}")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    np.savez_compressed(
        output_path,
        keys=np.array(keys),
        valid=np.array(valid, dtype=bool),
        roll=np.array(roll, dtype=np.float32),
        center=np.array(center, dtype=np.float32),
        features=np.stack(features).astype(np.float32),
    )
    stats = {"images": len(keys), "valid": int(np.sum(valid)), "path": output_path}
    print(f"Đã ghi cache {stats['valid']}/{stats['images']} ảnh hợp lệ vào {output_path}")
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifests", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--output", default=LANDMARK_CACHE_PATH)
    args = parser.parse_args()

    paths = []
    for name in args.manifests:
        manifest_path = os.path.join(PROCESSED_DIR, f"{name}_manifest.csv")
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"Không tìm thấy manifest: {manifest_path}")
        paths.extend(pd.read_csv(manifest_path)["image_path"].tolist())
    build_cache(paths, args.output)


if __name__ == "__main__":
    main()
