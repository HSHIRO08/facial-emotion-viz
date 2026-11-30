"""
Suy luận real-time: nhận dạng biểu cảm khuôn mặt từ webcam. Mỗi khung hình: MediaPipe FaceLandmarker
-> (căn chỉnh khuôn mặt theo mắt nếu checkpoint được train với align) -> crop -> tiền xử lý
(preprocessing.py, cùng hàm với train/evaluate) -> model (kèm đặc trưng hình học nếu là model lai).

Pipeline tiền xử lý và đặc trưng được đọc từ metadata của checkpoint; checkpoint cũ không có
metadata dùng pipeline "baseline".

Chống nhảy nhãn: xác suất và bbox được làm mượt bằng EMA, sau đó trạng thái hiển thị chỉ được chốt
một lần mỗi EMOTION_UPDATE_INTERVAL_SECONDS (EmotionStateTracker, trung bình xác suất trong khoảng).
Mất khuôn mặt thì xoá trạng thái, không hiển thị kết quả cũ.

Nhấn 'q' để thoát, 's' để bật/tắt ghi lịch sử cảm xúc ra CSV (EMOTION_HISTORY_CSV).
Cửa sổ hiển thị tự co vừa màn hình (MAX_DISPLAY_*), có nút Start/Pause (bấm chuột) để tạm dừng/
tiếp tục xử lý video mà không cần đóng ứng dụng.
"""

import argparse
import os
import time

import cv2
import numpy as np
import torch

from alignment import landmarks_to_array
from checkpoint_io import load_checkpoint
from config import (
    BBOX_SMOOTHING_ALPHA,
    CAMERA_MAX_CONSECUTIVE_FAILURES,
    CHECKPOINT_DIR,
    CLASS_LABELS,
    DEVICE,
    EMOTION_HISTORY_CSV,
    EMOTION_UPDATE_INTERVAL_SECONDS,
    PROB_SMOOTHING_ALPHA,
    REALTIME_CONFIDENCE_THRESHOLD,
    REALTIME_INFERENCE_STRIDE,
)
from emotion_state import EmotionStateTracker, append_history_row
from face_landmarks import create_face_landmarker, detect_landmarks
from face_pipeline import analyze_face, crop_to_model_input
from model import run_model

BAR_CHART_COLOR = (255, 180, 0)
BAR_CHART_WIDTH = 220
BAR_CHART_ROW_HEIGHT = 26

WINDOW_NAME = "Facial Expression Recognition (Real-time)"
MAX_DISPLAY_WIDTH, MAX_DISPLAY_HEIGHT = 1100, 650  # giới hạn kích thước cửa sổ để vừa màn hình
BUTTON_WIDTH, BUTTON_HEIGHT = 110, 44
BUTTON_MARGIN = 16


class _UIState:
    """Trạng thái UI chia sẻ giữa vòng lặp chính và callback chuột (nút Start/Pause)."""

    def __init__(self):
        self.paused = False


def _button_rects(display_width, display_height):
    """Toạ độ 2 nút Start/Pause (x1, y1, x2, y2) trên frame đã phóng to, góc dưới trái."""
    y2 = display_height - BUTTON_MARGIN
    y1 = y2 - BUTTON_HEIGHT
    start_x1 = BUTTON_MARGIN
    start_x2 = start_x1 + BUTTON_WIDTH
    pause_x1 = start_x2 + BUTTON_MARGIN
    pause_x2 = pause_x1 + BUTTON_WIDTH
    return {
        "start": (start_x1, y1, start_x2, y2),
        "pause": (pause_x1, y1, pause_x2, y2),
    }


def _on_mouse(event, x, y, flags, state):
    if event != cv2.EVENT_LBUTTONDOWN:
        return
    rects = state["rects"]
    ui_state = state["ui_state"]

    def _inside(rect):
        x1, y1, x2, y2 = rect
        return x1 <= x <= x2 and y1 <= y <= y2

    if _inside(rects["start"]):
        ui_state.paused = False
    elif _inside(rects["pause"]):
        ui_state.paused = True


def _draw_buttons(display_frame, rects, paused):
    start_color = (0, 180, 0) if paused else (0, 100, 0)
    pause_color = (0, 140, 230) if not paused else (0, 70, 120)

    for key, color, text in (("start", start_color, "Start"), ("pause", pause_color, "Pause")):
        x1, y1, x2, y2 = rects[key]
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (255, 255, 255), 1)
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
        text_x = x1 + (BUTTON_WIDTH - text_size[0]) // 2
        text_y = y1 + (BUTTON_HEIGHT + text_size[1]) // 2
        cv2.putText(display_frame, text, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    if paused:
        cv2.putText(
            display_frame, "PAUSED", (BUTTON_MARGIN, rects["start"][1] - 12),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 140, 230), 2,
        )


def _ema_update(previous, current, alpha):
    """Exponential moving average: previous=None nghĩa là khởi tạo trực tiếp bằng current."""
    if previous is None:
        return current
    return alpha * current + (1 - alpha) * previous


def _draw_probability_bar_chart(frame, class_probs):
    """Vẽ side panel nhỏ hiển thị % của tất cả các lớp cảm xúc, sắp xếp giảm dần."""
    height, width = frame.shape[0], frame.shape[1]
    panel_x = width - BAR_CHART_WIDTH - 10
    panel_y = 10
    order = np.argsort(class_probs)[::-1]

    overlay = frame.copy()
    panel_h = BAR_CHART_ROW_HEIGHT * len(CLASS_LABELS) + 10
    cv2.rectangle(overlay, (panel_x, panel_y), (panel_x + BAR_CHART_WIDTH, panel_y + panel_h), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    for row, class_idx in enumerate(order):
        label = CLASS_LABELS[class_idx]
        prob = float(class_probs[class_idx])
        y = panel_y + 10 + row * BAR_CHART_ROW_HEIGHT
        bar_max_width = BAR_CHART_WIDTH - 100
        bar_width = int(bar_max_width * prob)
        cv2.rectangle(frame, (panel_x + 85, y), (panel_x + 85 + bar_width, y + 16), BAR_CHART_COLOR, -1)
        cv2.putText(frame, label[:8], (panel_x + 5, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(
            frame, f"{prob:.0%}", (panel_x + 85 + bar_max_width + 5, y + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
            (255, 255, 255), 1,
        )


def _draw_status_text(frame, text, y, color=(255, 255, 255)):
    cv2.putText(frame, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)


def run(checkpoint_path, camera_index=0, log_history=False):
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Không tìm thấy checkpoint tại {checkpoint_path}. Hãy chạy train.py trước, "
            "hoặc truyền --checkpoint tới file .pt khác."
        )

    model, preprocess_cfg, feature_stats, _ = load_checkpoint(checkpoint_path, DEVICE)
    model.eval()
    use_features = bool(getattr(model, "uses_features", False))
    if use_features and feature_stats is None:
        raise ValueError("Checkpoint dùng đặc trưng hình học nhưng thiếu feature_stats.")
    preprocess_name = "enhanced" if (preprocess_cfg.align or preprocess_cfg.clahe) else "baseline"
    tracker = EmotionStateTracker(CLASS_LABELS, EMOTION_UPDATE_INTERVAL_SECONDS, REALTIME_CONFIDENCE_THRESHOLD)

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print(f"Không thể mở webcam (index={camera_index}). Kiểm tra camera đã kết nối chưa.")
        return

    capture_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    capture_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    display_scale = min(MAX_DISPLAY_WIDTH / capture_width, MAX_DISPLAY_HEIGHT / capture_height)
    display_width = int(capture_width * display_scale)
    display_height = int(capture_height * display_scale)
    button_rects = _button_rects(display_width, display_height)

    ui_state = _UIState()
    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, _on_mouse, {"rects": button_rects, "ui_state": ui_state})

    smoothed_probs = None
    smoothed_bbox = None
    smoothed_crop_bbox = None
    last_rendered_frame = None
    frame_index = 0
    failures = 0

    try:
        with create_face_landmarker() as landmarker:
            while cap.isOpened():
                success, frame = cap.read()
                if not success:
                    failures += 1
                    if failures >= CAMERA_MAX_CONSECUTIVE_FAILURES:
                        print(f"Camera không trả về frame sau {failures} lần đọc liên tiếp; dừng.")
                        break
                    continue
                failures = 0

                if ui_state.paused:
                    # Vẫn đọc frame để không làm nghẽn buffer camera, nhưng không xử lý/cập nhật kết quả.
                    display_frame = (
                        cv2.resize(last_rendered_frame, (display_width, display_height))
                        if last_rendered_frame is not None
                        else cv2.resize(frame, (display_width, display_height))
                    )
                    _draw_buttons(display_frame, button_rects, ui_state.paused)
                    cv2.imshow(WINDOW_NAME, display_frame)
                    key = cv2.waitKey(30) & 0xFF
                    if key == ord("q"):
                        break
                    continue

                timestamp_ms = int(cv2.getTickCount() / cv2.getTickFrequency() * 1000)
                landmarks = None
                face_landmarks = detect_landmarks(landmarker, frame, timestamp_ms)
                if face_landmarks is not None:
                    landmarks = landmarks_to_array(face_landmarks, frame.shape)

                geometry = analyze_face(frame, landmarks, preprocess_cfg) if landmarks is not None else None

                if geometry is not None:
                    smoothed_bbox = _ema_update(
                        smoothed_bbox, np.array(geometry.display_bbox, dtype=np.float32), BBOX_SMOOTHING_ALPHA
                    )
                    smoothed_crop_bbox = _ema_update(
                        smoothed_crop_bbox, np.array(geometry.crop_bbox, dtype=np.float32), BBOX_SMOOTHING_ALPHA
                    )
                    if frame_index % max(1, REALTIME_INFERENCE_STRIDE) == 0:
                        crop_bbox = tuple(int(v) for v in smoothed_crop_bbox)
                        face_input = crop_to_model_input(geometry.crop_frame, crop_bbox, preprocess_cfg)
                        if face_input is not None:
                            image_tensor = torch.from_numpy(face_input).unsqueeze(0).to(DEVICE)
                            feature_tensor = None
                            if use_features:
                                vector = feature_stats.transform(geometry.features)
                                feature_tensor = torch.from_numpy(vector.astype(np.float32)).unsqueeze(0).to(DEVICE)
                            with torch.no_grad():
                                logits = run_model(model, image_tensor, feature_tensor)
                                raw_probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
                            smoothed_probs = _ema_update(smoothed_probs, raw_probs, PROB_SMOOTHING_ALPHA)
                            state = tracker.update(smoothed_probs, time.monotonic())
                            if state.is_new and log_history and state.confident:
                                append_history_row(state.label, state.confidence)
                    frame_index += 1
                else:
                    # Mất mặt: xoá mọi trạng thái để không hiển thị kết quả cũ.
                    smoothed_probs = None
                    smoothed_bbox = None
                    smoothed_crop_bbox = None
                    tracker.reset()

                last_rendered_frame = frame
                display_frame = cv2.resize(frame, (display_width, display_height))

                if smoothed_bbox is not None:
                    x1, y1, x2, y2 = (int(v * display_scale) for v in smoothed_bbox)
                    cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

                _draw_status_text(
                    display_frame,
                    f"Preprocess: {preprocess_name}{' + geometry' if use_features else ''}"
                    f" | updates every {EMOTION_UPDATE_INTERVAL_SECONDS:g}s",
                    display_height - 80,
                )

                state = tracker.current
                if state is None:
                    _draw_status_text(display_frame, "No face detected", 30, (0, 140, 230))
                else:
                    _draw_probability_bar_chart(display_frame, state.probs)
                    if state.confident:
                        cv2.putText(
                            display_frame, f"Emotion: {state.label} ({state.confidence:.0%})", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2,
                        )
                    else:
                        _draw_status_text(display_frame, f"Uncertain ({state.confidence:.0%})", 30, (0, 140, 230))
                    next_in = tracker.seconds_until_update(time.monotonic())
                    _draw_status_text(display_frame, f"Next update in {next_in:.1f}s", 55)

                _draw_buttons(display_frame, button_rects, ui_state.paused)
                cv2.imshow(WINDOW_NAME, display_frame)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                if key == ord("s"):
                    log_history = not log_history
                    print(f"Ghi lịch sử cảm xúc: {'BẬT' if log_history else 'TẮT'} -> {EMOTION_HISTORY_CSV}")
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=os.path.join(CHECKPOINT_DIR, "best_model.pt"))
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--log-history", action="store_true", help="Ghi lịch sử cảm xúc ra CSV ngay từ đầu")
    args = parser.parse_args()

    run(args.checkpoint, args.camera, args.log_history)
