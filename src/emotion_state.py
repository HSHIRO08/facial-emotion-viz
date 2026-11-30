"""
Trạng thái cảm xúc ổn định theo khoảng thời gian + ghi lịch sử CSV (không phụ thuộc OpenCV/model).

EmotionStateTracker giữ MỘT trạng thái cố định trong `hold_seconds` thay vì đổi theo từng frame:
    - Lần cập nhật đầu tiên chốt ngay (người dùng thấy kết quả tức thì).
    - Sau đó, xác suất của mọi frame trong khoảng hiện tại được lấy trung bình (bỏ phiếu mềm) và chỉ
      chốt thành trạng thái mới khi hết khoảng thời gian.
    - reset() khi mất khuôn mặt để không hiển thị kết quả cũ.
Chỉ lưu tổng xác suất và số frame nên không tăng bộ nhớ theo thời gian.
"""

import csv
import os
from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Sequence

import numpy as np

from config import EMOTION_HISTORY_CSV


@dataclass(frozen=True)
class EmotionState:
    label: str
    confidence: float
    probs: np.ndarray
    confident: bool  # confidence >= ngưỡng tin cậy
    is_new: bool  # True ở lần chốt trạng thái mới (dùng để ghi lịch sử đúng 1 lần mỗi khoảng)


class EmotionStateTracker:
    def __init__(self, class_labels: Sequence[str], hold_seconds: float, confidence_threshold: float):
        if hold_seconds < 0:
            raise ValueError(f"hold_seconds phải >= 0, nhận được: {hold_seconds}")
        if not 0.0 <= confidence_threshold <= 1.0:
            raise ValueError(f"confidence_threshold phải trong [0, 1], nhận được: {confidence_threshold}")
        self.class_labels = list(class_labels)
        self.hold_seconds = hold_seconds
        self.confidence_threshold = confidence_threshold
        self.reset()

    def reset(self) -> None:
        self._committed: Optional[np.ndarray] = None
        self._window_start: Optional[float] = None
        self._window_sum: Optional[np.ndarray] = None
        self._window_count = 0

    def _make_state(self, probs: np.ndarray, is_new: bool) -> EmotionState:
        index = int(np.argmax(probs))
        confidence = float(probs[index])
        return EmotionState(
            label=self.class_labels[index],
            confidence=confidence,
            probs=probs,
            confident=confidence >= self.confidence_threshold,
            is_new=is_new,
        )

    @property
    def current(self) -> Optional[EmotionState]:
        return None if self._committed is None else self._make_state(self._committed, False)

    def seconds_until_update(self, now: float) -> float:
        if self._window_start is None:
            return 0.0
        return max(0.0, self.hold_seconds - (now - self._window_start))

    def update(self, probs: np.ndarray, now: float) -> EmotionState:
        """Nạp xác suất của frame hiện tại; trả về trạng thái đang được giữ (is_new=True nếu vừa chốt)."""
        probs = np.asarray(probs, dtype=np.float64)
        if probs.shape != (len(self.class_labels),):
            raise ValueError(f"probs phải có shape ({len(self.class_labels)},), nhận được {probs.shape}")

        if self._committed is None:
            self._committed = probs.copy()
            self._window_start = now
            self._window_sum = np.zeros_like(probs)
            self._window_count = 0
            return self._make_state(self._committed, True)

        self._window_sum += probs
        self._window_count += 1
        if now - self._window_start >= self.hold_seconds:
            self._committed = self._window_sum / self._window_count
            self._window_start = now
            self._window_sum = np.zeros_like(probs)
            self._window_count = 0
            return self._make_state(self._committed, True)
        return self._make_state(self._committed, False)


def append_history_row(label: str, confidence: float, path: str = EMOTION_HISTORY_CSV, now: Optional[datetime] = None):
    """Thêm 1 dòng (timestamp, label, confidence) vào CSV; tự tạo thư mục và header nếu cần."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    file_exists = os.path.isfile(path)
    timestamp = (now or datetime.now()).isoformat(timespec="seconds")
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["timestamp", "label", "confidence"])
        writer.writerow([timestamp, label, f"{confidence:.4f}"])
