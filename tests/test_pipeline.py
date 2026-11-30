"""Kiểm thử không cần webcam/MediaPipe/GPU: dữ liệu tổng hợp.

Chạy từ thư mục gốc dự án:  .venv\\Scripts\\python.exe -m unittest discover -s tests
"""

import csv
import os
import sys
import tempfile
import unittest
from datetime import datetime

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import alignment  # noqa: E402
import build_manifest_template as bmt  # noqa: E402
import emotion_state  # noqa: E402
import face_pipeline  # noqa: E402
import geometric_features as gf  # noqa: E402
import model as model_module  # noqa: E402
import preprocessing as pp  # noqa: E402
from config import NUM_CLASSES  # noqa: E402


def synthetic_landmarks(roll_degrees=0.0, scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    pts = rng.uniform(20, 80, size=(478, 2)).astype(np.float32)
    pts[33], pts[133] = (30, 40), (45, 40)  # mắt phải của người
    pts[362], pts[263] = (55, 40), (70, 40)  # mắt trái của người
    pts *= scale
    if roll_degrees:
        matrix = alignment.rotation_matrix(pts.mean(axis=0), -roll_degrees)
        pts = alignment.rotate_points(pts, matrix)
    return pts


def synthetic_image(size=64, seed=0):
    return np.random.default_rng(seed).integers(0, 256, size=(size, size, 3), dtype=np.uint8)


class PreprocessingTests(unittest.TestCase):
    def test_baseline_output_shape_dtype_range(self):
        out = pp.preprocess_face(synthetic_image(), pp.PreprocessConfig())
        self.assertEqual(out.shape, (3, pp.IMAGE_SIZE, pp.IMAGE_SIZE))
        self.assertEqual(out.dtype, np.float32)
        self.assertTrue(np.isfinite(out).all())

    def test_enhanced_is_deterministic(self):
        cfg = pp.PreprocessConfig.from_preset("enhanced")
        img = synthetic_image()
        np.testing.assert_array_equal(pp.preprocess_face(img, cfg), pp.preprocess_face(img, cfg))

    def test_clahe_gamma_and_denoise_keep_uint8_shape(self):
        img = synthetic_image(32)
        self.assertEqual(pp.apply_clahe(img, 2.0, 8).shape, img.shape)
        self.assertEqual(pp.apply_clahe(img, 2.0, 8).dtype, np.uint8)
        self.assertEqual(pp.adjust_gamma(img, 1.5).dtype, np.uint8)
        for method in ("gaussian", "median", "bilateral"):
            cfg = pp.PreprocessConfig(denoise=method)
            self.assertEqual(pp.enhance_face(img, cfg).shape, img.shape)

    def test_gamma_changes_brightness_direction(self):
        img = np.full((8, 8, 3), 100, np.uint8)
        self.assertGreater(pp.adjust_gamma(img, 2.0).mean(), 100)
        self.assertLess(pp.adjust_gamma(img, 0.5).mean(), 100)

    def test_invalid_config_raises(self):
        with self.assertRaises(ValueError):
            pp.PreprocessConfig(denoise="unknown")
        with self.assertRaises(ValueError):
            pp.PreprocessConfig(gamma=0)
        with self.assertRaises(ValueError):
            pp.PreprocessConfig(denoise="median", denoise_kernel=4)

    def test_config_roundtrip(self):
        cfg = pp.PreprocessConfig.from_preset("enhanced")
        self.assertEqual(pp.PreprocessConfig.from_dict(cfg.to_dict()), cfg)


class AlignmentTests(unittest.TestCase):
    def test_alignment_levels_eyes(self):
        lm = synthetic_landmarks(roll_degrees=12)
        self.assertGreater(abs(alignment.estimate_roll_degrees(lm)), 5)
        result = alignment.align_face(np.zeros((100, 100, 3), np.uint8), lm)
        self.assertTrue(result.applied)
        right, left = alignment.eye_centers(result.landmarks)
        self.assertAlmostEqual(float(right[1]), float(left[1]), places=2)

    def test_invalid_landmarks_are_noop(self):
        img = np.zeros((50, 50, 3), np.uint8)
        nan_lm = synthetic_landmarks()
        nan_lm[33] = np.nan
        for bad in (None, np.zeros((10, 2), np.float32), nan_lm):
            result = alignment.align_face(img, bad)
            self.assertFalse(result.applied)
            self.assertIs(result.image, img)

    def test_degenerate_eyes_and_extreme_roll(self):
        img = np.zeros((50, 50, 3), np.uint8)
        same_eyes = synthetic_landmarks()
        same_eyes[[33, 133, 362, 263]] = (40, 40)
        self.assertFalse(alignment.align_face(img, same_eyes).applied)
        self.assertFalse(alignment.align_face(img, synthetic_landmarks(roll_degrees=80)).applied)

    def test_clip_bbox(self):
        self.assertEqual(alignment.clip_bbox(-10, -10, 500, 500, (100, 200, 3)), (0, 0, 200, 100))
        self.assertIsNone(alignment.clip_bbox(10, 10, 12, 12, (100, 100, 3)))
        self.assertIsNone(alignment.clip_bbox(300, 300, 400, 400, (100, 100, 3)))

    def test_landmark_bbox_inside_image(self):
        box = alignment.landmark_bbox(synthetic_landmarks(), (60, 60, 3))
        x1, y1, x2, y2 = box
        self.assertTrue(0 <= x1 < x2 <= 60 and 0 <= y1 < y2 <= 60)
        self.assertIsNone(alignment.landmark_bbox(None, (60, 60, 3)))


class GeometricFeatureTests(unittest.TestCase):
    def test_shape_and_finite(self):
        feats = gf.extract_geometric_features(synthetic_landmarks())
        self.assertEqual(feats.shape, (gf.NUM_GEOMETRIC_FEATURES,))
        self.assertTrue(np.isfinite(feats).all())

    def test_scale_invariance(self):
        base = gf.extract_geometric_features(synthetic_landmarks())
        np.testing.assert_allclose(base, gf.extract_geometric_features(synthetic_landmarks(scale=3.0)), atol=1e-4)

    def test_invalid_returns_none_and_flag_zero(self):
        self.assertIsNone(gf.extract_geometric_features(None))
        self.assertIsNone(gf.extract_geometric_features(np.zeros((5, 2))))
        vec = gf.standardize_features(None, np.zeros(gf.NUM_GEOMETRIC_FEATURES), np.ones(gf.NUM_GEOMETRIC_FEATURES))
        self.assertEqual(vec.shape, (gf.FEATURE_VECTOR_SIZE,))
        self.assertEqual(vec[-1], 0.0)

    def test_feature_stats_fit_transform(self):
        samples = np.stack([gf.extract_geometric_features(synthetic_landmarks(seed=s)) for s in range(10)])
        stats = gf.FeatureStats.fit(samples)
        restored = gf.FeatureStats.from_dict(stats.to_dict())
        vec = restored.transform(samples[0])
        self.assertEqual(vec.shape, (gf.FEATURE_VECTOR_SIZE,))
        self.assertEqual(vec[-1], 1.0)


class FacePipelineTests(unittest.TestCase):
    def test_no_face_returns_none(self):
        frame = np.zeros((80, 80, 3), np.uint8)
        self.assertIsNone(face_pipeline.analyze_face(frame, None, pp.PreprocessConfig()))

    def test_valid_face_and_model_input(self):
        frame = synthetic_image(100)
        cfg = pp.PreprocessConfig.from_preset("enhanced")
        geometry = face_pipeline.analyze_face(frame, synthetic_landmarks(roll_degrees=5), cfg)
        self.assertIsNotNone(geometry)
        self.assertIsNotNone(geometry.features)
        out = face_pipeline.crop_to_model_input(geometry.crop_frame, geometry.crop_bbox, cfg)
        self.assertEqual(out.shape, (3, pp.IMAGE_SIZE, pp.IMAGE_SIZE))

    def test_crop_outside_frame_returns_none(self):
        out = face_pipeline.crop_to_model_input(synthetic_image(50), (200, 200, 300, 300), pp.PreprocessConfig())
        self.assertIsNone(out)


class ModelTests(unittest.TestCase):
    def test_baseline_and_hybrid_forward(self):
        images = torch.randn(2, 3, pp.IMAGE_SIZE, pp.IMAGE_SIZE)
        features = torch.randn(2, gf.FEATURE_VECTOR_SIZE)
        for use_features in (False, True):
            net = model_module.build_model(use_geometric_features=use_features).eval()
            with torch.no_grad():
                out = model_module.run_model(net, images, features)
            self.assertEqual(out.shape, (2, NUM_CLASSES))

    def test_hybrid_requires_features(self):
        net = model_module.build_model(use_geometric_features=True).eval()
        with self.assertRaises(ValueError):
            model_module.run_model(net, torch.randn(1, 3, pp.IMAGE_SIZE, pp.IMAGE_SIZE))


class EmotionStateTests(unittest.TestCase):
    LABELS = ["a", "b", "c"]

    def make(self, hold=3.0):
        return emotion_state.EmotionStateTracker(self.LABELS, hold, 0.5)

    def test_first_update_commits_and_holds(self):
        t = self.make()
        s = t.update(np.array([0.8, 0.1, 0.1]), 0.0)
        self.assertTrue(s.is_new)
        self.assertEqual(s.label, "a")
        for now in (0.5, 1.0, 2.9):
            s = t.update(np.array([0.1, 0.8, 0.1]), now)
            self.assertEqual(s.label, "a")
            self.assertFalse(s.is_new)

    def test_commits_window_mean_after_interval(self):
        t = self.make()
        t.update(np.array([0.8, 0.1, 0.1]), 0.0)
        t.update(np.array([0.1, 0.8, 0.1]), 1.0)
        s = t.update(np.array([0.1, 0.8, 0.1]), 3.0)
        self.assertTrue(s.is_new)
        self.assertEqual(s.label, "b")

    def test_reset_clears_state(self):
        t = self.make()
        t.update(np.array([0.8, 0.1, 0.1]), 0.0)
        t.reset()
        self.assertIsNone(t.current)
        self.assertTrue(t.update(np.array([0.1, 0.1, 0.8]), 1.0).is_new)

    def test_confidence_flag_and_validation(self):
        t = self.make()
        self.assertFalse(t.update(np.array([0.4, 0.3, 0.3]), 0.0).confident)
        with self.assertRaises(ValueError):
            t.update(np.array([0.5, 0.5]), 1.0)
        with self.assertRaises(ValueError):
            emotion_state.EmotionStateTracker(self.LABELS, -1, 0.5)

    def test_history_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "sub", "history.csv")
            emotion_state.append_history_row("a", 0.91234, path, datetime(2024, 1, 2, 3, 4, 5))
            emotion_state.append_history_row("b", 0.5, path, datetime(2024, 1, 2, 3, 4, 8))
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["timestamp", "label", "confidence"])
        self.assertEqual(rows[1], ["2024-01-02T03:04:05", "a", "0.9123"])
        self.assertEqual(len(rows), 3)


class SplitTests(unittest.TestCase):
    def test_group_id_strips_variant_suffix(self):
        self.assertEqual(bmt.group_id("x", "reg_img1 (3).jpg"), bmt.group_id("x", "reg_img1.jpg"))
        self.assertNotEqual(bmt.group_id("x", "reg_img1.jpg"), bmt.group_id("y", "reg_img1.jpg"))

    def test_no_group_leakage(self):
        rows = []
        for label in ("a", "b"):
            for g in range(40):
                for v in range(3):
                    rows.append({"image_path": f"{label}/{g}_{v}.jpg", "label": label, "group": f"{label}/{g}"})
        data = pd.DataFrame(rows)
        train, val, test = bmt.split_by_group(data, num_folds=5, seed=1)
        bmt.assert_no_group_leakage(train, val, test)
        self.assertEqual(len(train) + len(val) + len(test), len(data))
        with self.assertRaises(AssertionError):
            bmt.assert_no_group_leakage(train, train, test)


if __name__ == "__main__":
    unittest.main()
