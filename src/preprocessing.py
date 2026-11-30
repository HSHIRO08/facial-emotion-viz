"""
Pipeline tiền xử lý ảnh khuôn mặt dùng chung cho train, validation, evaluate và real-time.

Thứ tự các bước (mọi nơi đều gọi cùng các hàm ở đây):
    căn chỉnh (alignment.py, tuỳ chọn) -> resize -> [augment, chỉ khi train] ->
    enhance (khử nhiễu, brightness/contrast, gamma, CLAHE, grayscale) -> chuẩn hoá -> tensor CHW

Ảnh trung gian luôn là RGB uint8 (H, W, 3). Cấu hình lấy từ config.PREPROCESS_PRESETS,
preset "baseline" tái hiện pipeline gốc (chỉ resize + chuẩn hoá) để so sánh công bằng.
"""

from dataclasses import asdict, dataclass
from typing import Any, Mapping, Optional

import cv2
import numpy as np

from config import (
    IMAGE_SIZE,
    IMAGENET_MEAN,
    IMAGENET_STD,
    PREPROCESS_PRESET,
    PREPROCESS_PRESETS,
    USE_TRANSFER_LEARNING,
)

DENOISE_METHODS = ("none", "gaussian", "median", "bilateral")


@dataclass(frozen=True)
class PreprocessConfig:
    """Tham số tiền xử lý. `align` chỉ báo hiệu có căn chỉnh khuôn mặt hay không; việc xoay
    thực hiện ở alignment.py (cần landmark), không nằm trong enhance_face()."""

    align: bool = False
    denoise: str = "none"
    denoise_kernel: int = 5
    bilateral_sigma_color: float = 40.0
    bilateral_sigma_space: float = 40.0
    clahe: bool = False
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: int = 8
    gamma: float = 1.0
    brightness: float = 0.0
    contrast: float = 1.0
    grayscale: bool = False

    def __post_init__(self):
        if self.denoise not in DENOISE_METHODS:
            raise ValueError(f"denoise phải thuộc {DENOISE_METHODS}, nhận được: {self.denoise!r}")
        if self.denoise_kernel < 1 or self.denoise_kernel % 2 == 0:
            raise ValueError(f"denoise_kernel phải là số lẻ >= 1, nhận được: {self.denoise_kernel}")
        if self.gamma <= 0:
            raise ValueError(f"gamma phải > 0, nhận được: {self.gamma}")
        if self.contrast <= 0:
            raise ValueError(f"contrast phải > 0, nhận được: {self.contrast}")
        if self.clahe_clip_limit <= 0:
            raise ValueError(f"clahe_clip_limit phải > 0, nhận được: {self.clahe_clip_limit}")
        if self.clahe_tile_grid < 1:
            raise ValueError(f"clahe_tile_grid phải >= 1, nhận được: {self.clahe_tile_grid}")
        if self.bilateral_sigma_color <= 0 or self.bilateral_sigma_space <= 0:
            raise ValueError("bilateral_sigma_color / bilateral_sigma_space phải > 0")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "PreprocessConfig":
        known = set(cls.__dataclass_fields__)
        unknown = set(values) - known
        if unknown:
            raise ValueError(f"Tham số tiền xử lý không hợp lệ: {sorted(unknown)}")
        return cls(**values)

    @classmethod
    def from_preset(cls, name: Optional[str] = None) -> "PreprocessConfig":
        name = PREPROCESS_PRESET if name is None else name
        if name not in PREPROCESS_PRESETS:
            raise ValueError(f"Preset tiền xử lý không tồn tại: {name!r}. Có sẵn: {sorted(PREPROCESS_PRESETS)}")
        return cls.from_dict(PREPROCESS_PRESETS[name])


def resize_face(image_rgb: np.ndarray, image_size: int = IMAGE_SIZE) -> np.ndarray:
    return cv2.resize(image_rgb, (image_size, image_size))


def _denoise(image: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    if cfg.denoise == "gaussian":
        return cv2.GaussianBlur(image, (cfg.denoise_kernel, cfg.denoise_kernel), 0)
    if cfg.denoise == "median":
        return cv2.medianBlur(image, cfg.denoise_kernel)
    if cfg.denoise == "bilateral":
        return cv2.bilateralFilter(image, cfg.denoise_kernel, cfg.bilateral_sigma_color, cfg.bilateral_sigma_space)
    return image


def adjust_gamma(image: np.ndarray, gamma: float) -> np.ndarray:
    """Gamma correction qua bảng tra LUT: out = 255 * (in / 255) ** (1 / gamma)."""
    if gamma <= 0:
        raise ValueError(f"gamma phải > 0, nhận được: {gamma}")
    table = (np.arange(256, dtype=np.float32) / 255.0) ** (1.0 / gamma) * 255.0
    return cv2.LUT(image, np.clip(table, 0, 255).astype(np.uint8))


def adjust_brightness_contrast(image: np.ndarray, brightness: float, contrast: float) -> np.ndarray:
    """out = contrast * in + brightness (brightness theo thang 0..255), có clip về uint8."""
    return cv2.convertScaleAbs(image, alpha=contrast, beta=brightness)


def apply_clahe(image_rgb: np.ndarray, clip_limit: float, tile_grid: int) -> np.ndarray:
    """CLAHE trên kênh sáng L của không gian LAB, giữ nguyên thông tin màu (a, b)."""
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


def to_grayscale_rgb(image_rgb: np.ndarray) -> np.ndarray:
    """Chuyển xám nhưng giữ 3 kênh giống nhau để tương thích backbone pretrain."""
    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)


def enhance_face(image_rgb: np.ndarray, cfg: PreprocessConfig) -> np.ndarray:
    """Áp dụng các bước cải thiện ảnh theo cfg. Đầu vào/ra: RGB uint8 (H, W, 3). Tất định."""
    if image_rgb.dtype != np.uint8 or image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Cần ảnh RGB uint8 (H, W, 3), nhận được dtype={image_rgb.dtype}, shape={image_rgb.shape}")

    image = _denoise(image_rgb, cfg)
    if cfg.brightness != 0.0 or cfg.contrast != 1.0:
        image = adjust_brightness_contrast(image, cfg.brightness, cfg.contrast)
    if cfg.gamma != 1.0:
        image = adjust_gamma(image, cfg.gamma)
    if cfg.clahe:
        image = apply_clahe(image, cfg.clahe_clip_limit, cfg.clahe_tile_grid)
    if cfg.grayscale:
        image = to_grayscale_rgb(image)
    return image


def normalize_face(image_rgb: np.ndarray) -> np.ndarray:
    """uint8 RGB -> float32 (H, W, 3) đã chuẩn hoá, khớp với backbone/model (xem model.py)."""
    image = image_rgb.astype(np.float32) / 255.0
    if USE_TRANSFER_LEARNING:
        return (image - np.array(IMAGENET_MEAN, dtype=np.float32)) / np.array(IMAGENET_STD, dtype=np.float32)
    return (image - 0.5) / 0.5


def to_chw_float(image_normalized: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(image_normalized.transpose(2, 0, 1), dtype=np.float32)


def preprocess_face(image_rgb: np.ndarray, cfg: PreprocessConfig, image_size: int = IMAGE_SIZE) -> np.ndarray:
    """resize -> enhance -> chuẩn hoá, trả về float32 (3, image_size, image_size).

    Dùng trực tiếp cho evaluate/real-time; dataset.py gọi cùng các hàm thành phần và chèn
    augmentation (chỉ khi train) giữa resize và enhance.
    """
    resized = resize_face(image_rgb, image_size)
    return to_chw_float(normalize_face(enhance_face(resized, cfg)))
