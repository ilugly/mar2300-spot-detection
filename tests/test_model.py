from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from mar_spots.dataset import Frame, Point
from mar_spots.image import DetectorImage


@unittest.skipUnless(find_spec("torch"), "PyTorch is optional")
class ModelTest(unittest.TestCase):
    def test_unsupported_device_is_rejected_before_loading_weights(self):
        from mar_spots.learning import load_model

        with self.assertRaisesRegex(ValueError, "Unsupported device"):
            load_model(Path("missing.pt"), "unknown")

    def test_contrast_ranking_can_filter_a_flat_frame(self):
        import torch

        from mar_spots.learning import predict

        model = torch.nn.Conv2d(1, 1, kernel_size=1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.zero_()
        counts = np.full((24, 24), 10, dtype=np.uint32)
        self.assertEqual(predict(model, counts, 10, min_score=0.51, ranking="contrast", center_radius_px=0), [])
        counts[3, 3] = 100
        first, = predict(model, counts, 1, min_score=0.51, ranking="contrast", center_radius_px=0)
        self.assertLessEqual(abs(first["x"] - 3), 1)
        self.assertLessEqual(abs(first["y"] - 3), 1)

    def test_evaluation_matches_close_points_and_only_counts_confirmed_false_positives(self):
        from mar_spots.learning import evaluate

        frames = [
            Frame(Path("close.mar2300"), "partial", "test", (Point(10, 10), Point(15, 10))),
            Frame(Path("empty.mar2300"), "complete", "test", (), complete=True),
        ]
        candidates = [{"x": 11, "y": 10, "score": 0.95}, {"x": 7, "y": 10, "score": 0.9}]
        image = DetectorImage(np.zeros((32, 32), dtype=np.uint32), {})
        with patch("mar_spots.learning.read_mar2300", return_value=image), patch(
            "mar_spots.learning.predict", side_effect=[candidates, candidates[:1]],
        ):
            result = evaluate(None, frames, "test", details=True)
        self.assertEqual(result["overall"]["matched_at_100"], 2)
        self.assertEqual(result["overall"]["false_positives_at_100"], 1)
        self.assertNotIn("false_positives_at_100", result["experiments"]["partial"])
        self.assertEqual(result["frame_results"][1]["false_positives"], candidates[:1])

    def test_center_pixels_do_not_suppress_nearby_spots(self):
        import torch
        from mar_spots.learning import predict

        model = torch.nn.Conv2d(1, 1, kernel_size=1)
        with torch.no_grad():
            model.weight.fill_(1)
            model.bias.zero_()
        for h, w in [(15, 17), (16, 18), (15, 18)]:
            counts = np.zeros((h, w), dtype=np.uint32)
            counts[(h-1)//2:h//2+1, (w-1)//2:w//2+1] = 1000
            counts[h//2, w//2+1] = 10
            points = predict(model, counts, 5, center_radius_px=0)
            self.assertEqual([(p["x"], p["y"]) for p in points], [(w//2+1, h//2)])

    def test_center_disk_is_excluded_before_neighbor_selection(self):
        import torch
        from mar_spots.learning import predict

        model = torch.nn.Conv2d(1, 1, kernel_size=1)
        with torch.no_grad():
            model.weight.fill_(1)
            model.bias.zero_()
        counts = np.zeros((41, 41), dtype=np.uint32)
        counts[20, 30] = 100
        counts[20, 31] = 10
        result = predict(model, counts, 2, center_radius_px=10)
        self.assertEqual([(p["x"], p["y"]) for p in result], [(31, 20)])

    def test_default_radius_masks_the_center_halo_and_keeps_a_weak_spot_outside(self):
        import torch
        from mar_spots.learning import predict

        model = torch.nn.Conv2d(1, 1, kernel_size=1)
        with torch.no_grad():
            model.weight.fill_(1)
            model.bias.zero_()
        counts = np.zeros((121, 121), dtype=np.uint32)
        counts[60, 110] = 1000
        counts[60, 111] = 10
        self.assertEqual([(p["x"], p["y"]) for p in predict(model, counts, 2)], [(111, 60)])
        self.assertEqual(predict(model, counts, 2, center_radius_px=100), [])

    def test_multiple_candidates_on_one_spot(self):
        from mar_spots.learning import evaluate

        frame = Frame(Path("frame.mar2300"), "series", "test",
                      (Point(8, 8), Point(20, 20)), complete=True)
        candidates = [{"x": x, "y": 8, "score": 0.9} for x in (4, 12, 16)]
        image = DetectorImage(np.zeros((41, 41), dtype=np.uint32), {})
        with patch("mar_spots.learning.read_mar2300", return_value=image), patch(
            "mar_spots.learning.predict", return_value=candidates,
        ):
            report = evaluate(None, [frame], "test", details=True)
        self.assertEqual(report["overall"]["recall_at_25"], 1)
        self.assertEqual(report["overall"]["precision_on_complete_frames_at_25"], 2 / 3)
        self.assertEqual(report["frame_results"][0]["false_positives"], candidates[2:])

    def test_synthetic_patches_can_train(self):
        import torch

        from mar_spots.model import SpotCNN, point_target, spot_loss

        torch.manual_seed(17)
        torch.set_num_threads(1)
        shape = (12, 16)
        positive = point_target(shape, (Point(4, 3), Point(15, 11)), radius=1)
        negative = point_target(shape, (), radius=1)
        self.assertEqual(int(positive.sum()), 8)
        self.assertEqual(int(negative.sum()), 0)
        target = torch.from_numpy(np.stack((positive, negative)))[:, None]
        images = target + torch.rand_like(target) * 0.1

        model = SpotCNN()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
        initial = spot_loss(model(images), target, positive_weight=10).item()
        for _ in range(20):
            optimizer.zero_grad()
            logits = model(images)
            loss = spot_loss(logits, target, positive_weight=10)
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            logits = model(images)
            self.assertEqual(logits.shape, target.shape)
            self.assertLess(spot_loss(logits, target, positive_weight=10).item(), initial)
            self.assertGreater(logits[target == 1].mean().item(), logits[target == 0].mean().item())

    def test_training_starts_from_supplied_weights(self):
        import torch

        from mar_spots.learning import load_model, train
        from mar_spots.model import SpotCNN

        torch.set_num_threads(1)
        frame = Frame(Path("example.mar2300"), "series", "train", (Point(12, 16),))
        image = DetectorImage(np.ones((32, 32), dtype=np.uint32), {})
        initial = SpotCNN()
        with torch.no_grad():
            for parameter in initial.parameters():
                parameter.fill_(0.25)

        with TemporaryDirectory() as directory:
            source = Path(directory) / "initial.pt"
            output = Path(directory) / "adapted.pt"
            torch.save(initial.state_dict(), source)
            with patch("mar_spots.learning.read_mar2300", return_value=image):
                train([frame], output, 1, "cpu", 17, init_checkpoint=source, learning_rate=1e-12)
            adapted = load_model(output, "cpu")
        for before, after in zip(initial.parameters(), adapted.parameters()):
            torch.testing.assert_close(before, after, rtol=0, atol=0)
