"""Private, authenticated single-frame inference service."""

import hmac
import io
import json
import os
import socket
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, UnidentifiedImageError

MAX_BYTES = 1_000_000
MAX_PIXELS = 1920 * 1080
MAX_DIMENSION = 1920
RATE_LIMIT = 30
RATE_WINDOW_SECONDS = 60


class InvalidImage(ValueError):
    pass


def decode_jpeg(data):
    try:
        with Image.open(io.BytesIO(data)) as image:
            if image.format != "JPEG":
                raise InvalidImage("JPEG required")
            width, height = image.size
            if width < 1 or height < 1 or width > MAX_DIMENSION or height > MAX_DIMENSION or width * height > MAX_PIXELS:
                raise InvalidImage("Image dimensions exceed limit")
            image.load()
            return np.ascontiguousarray(np.asarray(image.convert("RGB"))[:, :, ::-1])
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Invalid JPEG") from exc


class Predictor:
    def __init__(self, checkpoint_path):
        import torch
        from mediapipe.tasks.python import vision

        from checkpoint_io import load_checkpoint
        from config import DEVICE
        from face_landmarks import create_face_landmarker

        self.device = DEVICE
        self.torch = torch
        self.model, self.preprocess, self.stats, _ = load_checkpoint(checkpoint_path, DEVICE)
        if getattr(self.model, "uses_features", False) and self.stats is None:
            raise ValueError("Checkpoint uses geometric features but has no feature statistics")
        self.landmarker = create_face_landmarker(vision.RunningMode.IMAGE)

    def close(self):
        self.landmarker.close()

    def predict(self, frame):
        from alignment import landmarks_to_array
        from config import CLASS_LABELS, REALTIME_CONFIDENCE_THRESHOLD
        from face_landmarks import detect_landmarks_image
        from face_pipeline import analyze_face, crop_to_model_input
        from model import run_model

        found = detect_landmarks_image(self.landmarker, frame)
        if found is None:
            return {"status": "no_face", "label": None, "confidence": None}
        geometry = analyze_face(frame, landmarks_to_array(found, frame.shape), self.preprocess)
        if geometry is None:
            return {"status": "no_face", "label": None, "confidence": None}
        face = crop_to_model_input(geometry.crop_frame, geometry.crop_bbox, self.preprocess)
        if face is None:
            return {"status": "no_face", "label": None, "confidence": None}
        image = self.torch.from_numpy(face).unsqueeze(0).to(self.device)
        features = None
        if getattr(self.model, "uses_features", False):
            vector = self.stats.transform(geometry.features)
            features = self.torch.from_numpy(vector.astype(np.float32)).unsqueeze(0).to(self.device)
        with self.torch.inference_mode():
            probabilities = self.torch.softmax(run_model(self.model, image, features), dim=1)[0]
        if probabilities.numel() != len(CLASS_LABELS) or not bool(self.torch.isfinite(probabilities).all()):
            raise ValueError("Invalid model output")
        confidence, index = probabilities.max(dim=0)
        confidence = float(confidence.item())
        return {
            "status": "ok" if confidence >= REALTIME_CONFIDENCE_THRESHOLD else "uncertain",
            "label": CLASS_LABELS[int(index.item())],
            "confidence": confidence,
        }


class InferenceServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, secret, predictor):
        super().__init__(address, InferenceHandler)
        self.secret = secret.encode("utf-8")
        self.predictor = predictor
        self.workers = threading.BoundedSemaphore(8)
        self.inference = threading.Lock()
        self.rate_lock = threading.Lock()
        self.requests = deque()

    def get_request(self):
        conn, address = super().get_request()
        conn.settimeout(5)
        return conn, address

    def process_request(self, request, client_address):
        if not self.workers.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.workers.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.workers.release()

    def take_request(self):
        with self.rate_lock:
            now = time.monotonic()
            while self.requests and self.requests[0] <= now - RATE_WINDOW_SECONDS:
                self.requests.popleft()
            if len(self.requests) >= RATE_LIMIT:
                return False
            self.requests.append(now)
            return True

    def handle_error(self, request, client_address):
        print("Inference API: request handling failed", file=sys.stderr)


class InferenceHandler(BaseHTTPRequestHandler):
    server: InferenceServer

    def log_message(self, format, *args):
        pass

    def respond(self, status, payload):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def do_POST(self):
        if self.path != "/infer":
            self.respond(404, {"error": "not_found"})
            return
        self._infer()

    def _infer(self):
        if not self.server.take_request():
            self.respond(429, {"error": "rate_limited"})
            return
        secret = self.headers.get("Authorization", "").encode("utf-8")
        if not hmac.compare_digest(secret, b"Bearer " + self.server.secret):
            self.respond(401, {"error": "unauthorized"})
            return
        lengths = self.headers.get_all("Content-Length", [])
        if self.headers.get("Transfer-Encoding") or len(lengths) != 1 or not lengths[0].isascii() or not lengths[0].isdigit():
            self.respond(400, {"error": "invalid_length"})
            return
        length = int(lengths[0])
        if length < 1 or length > MAX_BYTES:
            self.respond(413, {"error": "invalid_size"})
            return
        if self.headers.get("Content-Type", "").lower() != "image/jpeg":
            self.respond(415, {"error": "jpeg_required"})
            return
        if not self.server.inference.acquire(blocking=False):
            self.respond(503, {"error": "busy"})
            return
        try:
            deadline = time.monotonic() + 5
            chunks = []
            remaining = length
            while remaining:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    raise socket.timeout()
                self.connection.settimeout(timeout)
                chunk = self.rfile.read1(min(remaining, 65536))
                if not chunk:
                    break
                chunks.append(chunk)
                remaining -= len(chunk)
            data = b"".join(chunks)
            if len(data) != length:
                self.respond(400, {"error": "invalid_length"})
                return
            try:
                frame = decode_jpeg(data)
            except InvalidImage:
                self.respond(400, {"error": "invalid_jpeg"})
                return
            try:
                result = self.server.predictor.predict(frame)
            except Exception:
                print("Inference API: inference failed", file=sys.stderr)
                self.respond(500, {"error": "inference_failed"})
                return
            self.respond(200, result)
        except (socket.timeout, ConnectionError):
            self.close_connection = True
        finally:
            self.server.inference.release()


def main():
    checkpoint = os.environ.get("EMOTION_CHECKPOINT")
    secret = os.environ.get("EMOTION_API_SECRET", "")
    if not checkpoint or not os.path.isfile(checkpoint):
        raise ValueError("EMOTION_CHECKPOINT must name an existing checkpoint")
    if len(secret.encode("utf-8")) < 32:
        raise ValueError("EMOTION_API_SECRET must be at least 32 bytes")
    old_checkpoint = os.path.join(os.path.dirname(__file__), "..", "checkpoints", "best_model.pt")
    if os.path.realpath(checkpoint) == os.path.realpath(old_checkpoint):
        print("WARNING: legacy best_model.pt used a leaked train/test split; results are not reliable.", file=sys.stderr)
    port = int(os.environ.get("EMOTION_API_PORT", "8765"))
    predictor = Predictor(checkpoint)
    try:
        server = InferenceServer(("127.0.0.1", port), secret, predictor)
        try:
            server.serve_forever()
        finally:
            server.server_close()
    finally:
        predictor.close()


if __name__ == "__main__":
    main()
