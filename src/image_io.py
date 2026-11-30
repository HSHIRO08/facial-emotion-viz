"""Tiện ích đọc ảnh và chuẩn hoá đường dẫn ảnh trong manifest (portable, hỗ trợ Unicode trên Windows)."""

import os

import cv2
import numpy as np

from config import PROJECT_ROOT


def imread_unicode(path: str):
    """cv2.imread trả None trên Windows nếu đường dẫn chứa ký tự Unicode (vd "Máy tính").

    Đọc file qua np.fromfile + cv2.imdecode để tránh giới hạn này. Trả None nếu không giải mã được.
    """
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def resolve_image_path(path: str) -> str:
    """Đường dẫn tương đối (so với PROJECT_ROOT) -> tuyệt đối; đường dẫn tuyệt đối giữ nguyên."""
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def manifest_key(path: str) -> str:
    """Khoá chuẩn hoá cho 1 ảnh: đường dẫn tương đối PROJECT_ROOT, dấu phân cách '/'.

    Cho phép manifest cũ (đường dẫn tuyệt đối) và manifest mới (tương đối) cùng trỏ tới 1 khoá cache.
    """
    absolute = os.path.normpath(resolve_image_path(path))
    try:
        relative = os.path.relpath(absolute, PROJECT_ROOT)
    except ValueError:  # khác ổ đĩa trên Windows
        relative = absolute
    return relative.replace(os.sep, "/")
