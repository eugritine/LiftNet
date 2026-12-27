from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from predict import encode
from train import batch, prepare


class PredictionTests(unittest.TestCase):
    def test_training_and_inference_crops(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = []
            for i, shape in enumerate(((61, 114), (111, 47), (80, 80))):
                image = np.random.default_rng(i).integers(0, 256, (*shape, 3), dtype=np.uint8)
                row = dict(id=str(i), image=f"{i}.png", mask=f"{i}_mask.png", value=170)
                Image.fromarray(image).save(root / row["image"])
                Image.fromarray(np.zeros(shape, dtype=np.uint8)).save(root / row["mask"])
                rows.append(row)
            training = prepare(root, rows, 352, "cpu")
            x, boxes, sizes = encode([root / r["image"] for r in rows], 352, "cpu")
            self.assertEqual(boxes, training[2])
            self.assertEqual(sizes, [(114, 61), (47, 111), (80, 80)])
            self.assertTrue(torch.equal(x, batch(training, slice(None))[0]))
