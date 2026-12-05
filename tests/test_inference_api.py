import http.client
import io
import os
import sys
import threading
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from inference_api import InferenceServer, MAX_BYTES, MAX_DIMENSION, Predictor, RATE_LIMIT


SECRET = "a" * 32


def jpeg(size=(10, 10)):
    output = io.BytesIO()
    Image.new("RGB", size).save(output, "JPEG")
    return output.getvalue()


class FakePredictor:
    def __init__(self):
        self.calls = 0
        self.fail = False

    def predict(self, frame):
        self.calls += 1
        if self.fail:
            raise RuntimeError("sensitive details must not appear in response")
        return {"status": "no_face", "label": None, "confidence": None}


class InferenceApiTest(unittest.TestCase):
    def setUp(self):
        self.predictor = FakePredictor()
        self.server = InferenceServer(("127.0.0.1", 0), SECRET, self.predictor)
        self.thread = threading.Thread(target=self.server.serve_forever)
        self.thread.start()

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()

    def request(self, data, secret=SECRET, content_type="image/jpeg", path="/infer"):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            conn.request("POST", path, data, {
                "Authorization": "Bearer " + secret,
                "Content-Type": content_type,
            })
            response = conn.getresponse()
            return response.status, response.read()
        finally:
            conn.close()

    def test_authentication_and_input_validation(self):
        self.assertEqual(self.request(jpeg(), secret="wrong")[0], 401)
        self.assertEqual(self.request(jpeg(), path="/missing")[0], 404)
        self.assertEqual(self.request(jpeg(), content_type="image/png")[0], 415)
        self.assertEqual(self.request(b"not an image")[0], 400)
        self.assertEqual(self.request(jpeg((MAX_DIMENSION + 1, 1)))[0], 400)
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=5)
        try:
            conn.putrequest("POST", "/infer")
            conn.putheader("Authorization", "Bearer " + SECRET)
            conn.putheader("Content-Type", "image/jpeg")
            conn.putheader("Content-Length", str(MAX_BYTES + 1))
            conn.endheaders()
            response = conn.getresponse()
            self.assertEqual(response.status, 413)
            response.read()
        finally:
            conn.close()
        self.assertEqual(self.predictor.calls, 0)

    def test_success_and_error_do_not_leak_details(self):
        status, body = self.request(jpeg())
        self.assertEqual(status, 200)
        self.assertEqual(body, b'{"status": "no_face", "label": null, "confidence": null}')
        self.predictor.fail = True
        status, body = self.request(jpeg())
        self.assertEqual(status, 500)
        self.assertNotIn(b"sensitive", body)

    def test_rate_and_load_limits(self):
        self.server.inference.acquire()
        try:
            self.assertEqual(self.request(jpeg())[0], 503)
        finally:
            self.server.inference.release()
        for _ in range(RATE_LIMIT - 1):
            self.assertEqual(self.request(jpeg())[0], 200)
        self.assertEqual(self.request(jpeg())[0], 429)


class PredictorTest(unittest.TestCase):
    def test_face_and_uncertain_results_use_model_classes(self):
        import torch
        from config import CLASS_LABELS

        predictor = Predictor.__new__(Predictor)
        predictor.torch = torch
        predictor.device = "cpu"
        predictor.landmarker = object()
        predictor.model = object()
        predictor.preprocess = object()
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        geometry = type("Geometry", (), {"crop_frame": frame, "crop_bbox": (0, 0, 10, 10)})()
        with patch("face_landmarks.detect_landmarks_image", return_value=[object()]), \
             patch("alignment.landmarks_to_array", return_value=np.zeros((1, 2))), \
             patch("face_pipeline.analyze_face", return_value=geometry), \
             patch("face_pipeline.crop_to_model_input", return_value=np.zeros((3, 10, 10), dtype=np.float32)), \
             patch("model.run_model", return_value=torch.tensor([[10., 0., 0., 0., 0., 0.]])):
            result = predictor.predict(frame)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["label"], CLASS_LABELS[0])
            self.assertGreater(result["confidence"], 0.99)
        with patch("face_landmarks.detect_landmarks_image", return_value=[object()]), \
             patch("alignment.landmarks_to_array", return_value=np.zeros((1, 2))), \
             patch("face_pipeline.analyze_face", return_value=geometry), \
             patch("face_pipeline.crop_to_model_input", return_value=np.zeros((3, 10, 10), dtype=np.float32)), \
             patch("model.run_model", return_value=torch.zeros((1, len(CLASS_LABELS)))):
            result = predictor.predict(frame)
            self.assertEqual(result["status"], "uncertain")
            self.assertIn(result["label"], CLASS_LABELS)
        with patch("face_landmarks.detect_landmarks_image", return_value=None):
            self.assertEqual(predictor.predict(frame)["status"], "no_face")


if __name__ == "__main__":
    unittest.main()
