"""Native-resolution metrics and aggregation tests."""

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from evaluate import Annotation, evaluate, restore


class MetricTests(unittest.TestCase):
    def test_letterbox_and_threshold(self):
        p = np.ones((352, 352), np.float32)
        p[88:264] = 0
        p[88:264, :176] = .5
        pred = restore(p, [0, 88, 352, 176], (32, 64))
        self.assertTrue(pred[:, :32].all())
        self.assertFalse(pred[:, 32:].any())
        with self.assertRaises(ValueError):
            restore(p, [0, 87, 352, 176], (32, 64))

    def test_overlap_and_healthy_pixels(self):
        mask = np.array([[170, 170, 85], [255, 255, 0]], np.uint8)
        pred = np.array([[1, 0, 1], [1, 0, 1]], bool)
        result = Annotation(mask, 170, "dad").score(pred)
        self.assertAlmostEqual(result["dice"], 1/3)
        self.assertAlmostEqual(result["iou"], 1/5)
        self.assertAlmostEqual(result["recall"], 1/2)
        self.assertAlmostEqual(result["healthy"], 1/2)
        self.assertIsNone(result["small_recall"])

    def test_boundary_tolerance_and_empty_prediction(self):
        mask = np.zeros((512, 512), np.uint8)
        mask[10, 10] = 1
        truth = Annotation(mask, 1, "plant")
        for dy, dx, expected in ((0, 2, 1.), (2, 2, 0.), (0, 3, 0.)):
            pred = np.zeros_like(mask, dtype=bool)
            pred[10+dy, 10+dx] = True
            self.assertEqual(truth.score(pred)["bf1"], expected)
        scores = truth.score(np.zeros_like(mask, dtype=bool))
        self.assertEqual(scores["bf1"], 0.)
        self.assertEqual(scores["dice"], 0.)
        self.assertIsNone(scores["healthy"])

    def test_small_components(self):
        mask = np.zeros((512, 512), np.uint8)
        mask[0, 0] = mask[1, 1] = 1
        mask[4, 4:7] = 1
        mask[10:18, 10:18] = 1
        truth = Annotation(mask, 1, "plant")
        self.assertEqual(sorted(truth.areas), [2, 3])
        pred = np.zeros_like(mask, dtype=bool)
        pred[0, 0] = pred[4, 4] = True
        self.assertEqual(truth.score(pred)["small_recall"], .5)

    def test_three_runs_and_source_groups(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "raw").mkdir()
            rows = []
            for i, group in enumerate(("A", "A", "B")):
                Image.new("L", (32, 32), 1).save(root / "raw" / f"{i}.png")
                rows.append(dict(id=str(i), group=group, split="val", mask=f"{i}.png", value=1))
            (root / "val.json").write_text(json.dumps(rows))
            paths = []
            for seed, values in zip((17, 29, 43), ((1, 1, 0), (0, 1, 0), (0, 1, 0))):
                p = np.broadcast_to(np.array(values, np.float32)[:, None, None], (3, 352, 352))
                paths.append(root / f"{seed}.npz")
                np.savez(paths[-1], p=p, boxes=np.tile([0, 0, 352, 352], (3, 1)))
            out = root / "report"
            result = evaluate(root, "plant", paths, output=out, seeds=[17, 29, 43])
            self.assertAlmostEqual(result["mean"]["dice"], 4/9)
            self.assertEqual(result["groups"], 2)
            self.assertEqual(result["runs"][0]["seed"], 17)
            self.assertIsNone(result["mean"]["small_recall"])
            self.assertEqual(json.loads((out / "metrics.json").read_text()), result)
            with (out / "groups.csv").open() as stream:
                groups = list(csv.DictReader(stream))
            self.assertAlmostEqual(float(groups[0]["dice"]), 2/3)
            self.assertAlmostEqual(float(groups[1]["dice"]), 0.)

    def test_original_labels_and_transfer(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = dict(id="leaf_007", group="leaf", split="val", value=170)
            (root / "val.json").write_text(json.dumps([row]))
            labels = root / "Labeled Images"
            labels.mkdir()
            rgba = np.full((96, 96, 4), 255, np.uint8)
            rgba[0, 0, :3] = 170
            image = labels / "7_label.png"
            Image.fromarray(rgba).save(image)
            with ZipFile(root / "labels.zip", "w") as archive:
                archive.write(image, "Labeled Images/7_label.png")
            path = root / "prediction.npz"
            np.savez(path, p=np.ones((1, 352, 352), np.float32), boxes=[[0, 0, 352, 352]])
            direct = evaluate(root, "dad", [path], labels)
            transfer = evaluate(root, "dad", [path], root / "labels.zip", source="plant")
            self.assertEqual(direct["mean"], transfer["mean"])
            self.assertEqual(transfer["source"], "plant")
            self.assertEqual(transfer["target"], "dad")
            self.assertEqual(transfer["mean"]["healthy"], 1.)
            self.assertAlmostEqual(transfer["mean"]["dice"], 2/(96*96+1))
            with self.assertRaises(ValueError):
                evaluate(root, "plant", [path], source="dad")
            with self.assertRaises(ValueError):
                evaluate(root, "dad", [path])


if __name__ == "__main__":
    unittest.main()
