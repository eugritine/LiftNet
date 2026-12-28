from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
from PIL import Image

from predict import annotation


ROOT = Path(__file__).resolve().parents[1]


class PredictionTest(unittest.TestCase):
    def test_example_restores_the_mask_on_the_original_photo(self):
        photo = ROOT / "examples/leaf_051.png"
        with TemporaryDirectory() as tmp:
            subprocess.run(
                [sys.executable, ROOT / "predict.py", "--image", photo, "--predictions",
                 photo.with_suffix(".npz"), "--output", tmp],
                check=True, stdout=subprocess.PIPE,
            )
            with Image.open(photo) as image:
                original = np.array(image)
            with Image.open(Path(tmp) / "mask.png") as image:
                mask = np.array(image)
            with Image.open(Path(tmp) / "overlay.png") as image:
                overlay = np.array(image)
            self.assertEqual(mask.shape, original.shape[:2])
            self.assertEqual(np.unique(mask).tolist(), [0, 255])
            self.assertEqual(np.count_nonzero(mask), 4381)
            np.testing.assert_array_equal((overlay != original).any(axis=-1), mask > 0)

    def test_native_mask_is_checked_before_scoring(self):
        row = {"id": "leaf_051", "value": 170, "native_mask_sha256": "0" * 64}
        with TemporaryDirectory() as tmp, ZipFile(Path(tmp) / "labels.zip", "w") as labels:
            labels.writestr("Labeled Images/51_label.png", b"wrong annotation")
            with self.assertRaisesRegex(ValueError, "51_label.png"):
                annotation(row, Path(tmp), labels)
