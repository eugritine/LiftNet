import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from liftnet.data import batch, letterbox, load_images, read_split, sha256
from liftnet.metrics import Annotation
from liftnet.model import _exchange, _separate
from predict import load_predictions, restore
from prepare import load_splits


ROOT = Path(__file__).resolve().parents[1]


class DecoderTest(unittest.TestCase):
    def test_split_is_invertible(self):
        x = torch.arange(48.0).view(1, 2, 4, 6)
        low, detail = _separate(x)
        torch.testing.assert_close(torch.nn.functional.avg_pool2d(detail, 2), torch.zeros_like(low))
        reconstructed = low.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3) + detail
        torch.testing.assert_close(reconstructed, x)

    def test_exchange_preserves_mass_and_leaves_closed_sites_alone(self):
        x = torch.arange(18.0).view(1, 2, 3, 3)
        gate = torch.ones(1, 1, 3, 3)
        gate[:, :, 0, 0] = 0
        y = _exchange(x, gate)
        torch.testing.assert_close(y.sum((2, 3)), x.sum((2, 3)))
        torch.testing.assert_close(y[:, :, 0, 0], x[:, :, 0, 0])


class DataTest(unittest.TestCase):
    def test_paper_splits(self):
        for domain, counts in (("plant", (317, 42, 42)), ("dad", (112, 26, 17))):
            rows = load_splits(domain)
            groups = {r["group"] for r in rows["val"]}
            self.assertEqual((len(rows["train"]), len(rows["val"]), len(groups)), counts)
            self.assertTrue(groups.isdisjoint(r["group"] for r in rows["train"]))

    def test_validation_checks_masks_too(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            directory = root / "raw/val"
            directory.mkdir(parents=True)
            image = directory / "leaf"
            image.write_bytes(b"leaf")
            mask = directory / "label"
            mask.write_bytes(b"mask")
            entry = dict(id="leaf", image="val/leaf", mask="val/label", split="val",
                         sha256=sha256(image), mask_sha256=sha256(mask))
            (root / "val.json").write_text(json.dumps([entry]))
            mask.write_bytes(b"edited")
            with self.assertRaisesRegex(ValueError, "label"):
                read_split(root, "val")

    def test_training_and_inference_use_the_same_padding(self):
        with TemporaryDirectory() as tmp:
            photo = Path(tmp) / "photo.png"
            mask = Path(tmp) / "mask.png"
            Image.new("RGB", (13, 9), (16, 90, 7)).save(photo)
            Image.new("L", (13, 9), 170).save(mask)
            train, _ = load_images([photo], 32, "cpu", [(mask, 170)])
            infer, _ = load_images([photo], 32, "cpu")
            x, target, valid = batch(train, slice(None))
            y, _, _ = batch(infer, slice(None))
            torch.testing.assert_close(x, y)
            torch.testing.assert_close(target, valid)
            self.assertEqual(train[2], [(0, 5, 32, 22)])
            self.assertFalse(x[:, :, :5].any())
            self.assertEqual(letterbox((1, 5000), 352), (175, 0, 1, 352))


class ScoringTest(unittest.TestCase):
    def test_small_lesions_use_half_coverage_and_exclude_area_64(self):
        labels = np.zeros((512, 512), np.uint8)
        labels[:2, :2] = 97
        labels[7:15, 7:15] = 97
        ref = Annotation(labels, 97, "plant")
        self.assertEqual(ref.areas.tolist(), [4])
        pred = np.zeros_like(labels)
        pred[0, 0] = 255
        self.assertEqual(ref.score(pred)["small_recall"], 0)
        pred[1, 0] = 255
        self.assertEqual(ref.score(pred)["small_recall"], 1)

    def test_healthy_rate_ignores_leafminer_and_background(self):
        labels = np.array([[170, 255, 85], [170, 255, 0]], dtype=np.uint8)
        ref = Annotation(labels, 170, "dad")
        scores = ref.score(np.array([[1, 1, 1], [1, 0, 1]], dtype=bool))
        self.assertEqual(scores["healthy"], 0.5)
        self.assertIsNone(scores["small_recall"])
        self.assertEqual(scores["recall"], 1)
        self.assertEqual(ref.score(labels == 170)["bf1"], 1)
        self.assertEqual(ref.score(labels == 42)["bf1"], 0)

    def test_restore_removes_padding_before_thresholding(self):
        plane = np.array([[1, 1, 1], [0, .5, 1], [1, 1, 1]], dtype=np.float32)
        mask = restore(plane, (0, 1, 3, 1), (3, 1))
        np.testing.assert_array_equal(mask, [[False, True, True]])

    def test_example_and_image_order(self):
        photo = ROOT / "examples/leaf_051.png"
        archive = photo.with_suffix(".npz")
        with Image.open(photo) as im:
            sizes = [im.size]
        with self.assertRaisesRegex(ValueError, "order"):
            load_predictions(archive, ["leaf_025"], sizes)
        with self.assertRaisesRegex(ValueError, "No saved prediction"):
            load_predictions(archive, [photo.stem], sizes, image_sha256="unknown")
        with self.assertRaisesRegex(ValueError, "crop"):
            load_predictions(archive, [photo.stem], [(352, 352)])
        result, = load_predictions(archive, [photo.stem], sizes, image_sha256=sha256(photo))
        self.assertEqual(restore(*result).shape, (768, 1152))
