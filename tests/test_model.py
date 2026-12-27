"""CPU checks for LiftNet checkpoint compatibility and decoder behavior."""

import hashlib
import unittest

import torch

from liftnet import LiftNet, build
from liftnet.model import _exchange, _separate
from liftnet.regions import color_evidence


class ModelTests(unittest.TestCase):
    @torch.no_grad()
    def test_checkpoint_layout_and_heads(self):
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(17)
            model = build(pretrained=False).eval()
            image = torch.randn(1, 3, 352, 352)
        self.assertIsInstance(model, LiftNet)
        self.assertEqual(sum(p.numel() for p in model.parameters()), 62_839_398)
        # Ordered tensor names and shapes of the full segmentation checkpoint.
        layout = "\n".join(f"{k} {tuple(t.shape)}" for k, t in model.state_dict().items())
        self.assertEqual(
            hashlib.sha256(layout.encode()).hexdigest(),
            "0138545d5e4d3b107222b5c33037c2474cfc87572280c9289815a7d06e175c71",
        )
        image[:, :, :32] = 0
        regions, edges = model.supervision(image)
        self.assertEqual((len(regions), len(edges)), (3, 1))
        for logits in regions + edges:
            self.assertEqual(logits.shape, (1, 352, 352))
            self.assertTrue(torch.isfinite(logits).all())
        torch.testing.assert_close(model(image), regions[0], atol=0, rtol=0)

    def test_detail_and_exchange(self):
        features = torch.linspace(-1, 1, 2 * 4 * 6, dtype=torch.float64).view(1, 2, 4, 6)
        low, detail = _separate(features)
        base = low.repeat_interleave(2, 2).repeat_interleave(2, 3)
        torch.testing.assert_close(features, base + detail)
        torch.testing.assert_close(_separate(detail)[0], torch.zeros_like(low))
        result = _exchange(features, features[:, :1].sigmoid())
        torch.testing.assert_close(result.sum((2, 3)), features.sum((2, 3)))

    def test_color_evidence_excludes_padding(self):
        image = torch.ones(1, 3, 8, 12)
        image[:, :, :, :4] = 0
        image[:, :, :, 8:] = -1
        evidence = color_evidence(image, image[:, 0])
        self.assertEqual(evidence[:, :, :4].count_nonzero().item(), 0)
        self.assertTrue((evidence[:, :, 4:8] > 0).all())
        self.assertTrue((evidence[:, :, 8:] < 0).all())
