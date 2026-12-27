"""CPU regression tests for the training protocol."""

import hashlib
import io
import math
import unittest

import numpy as np
import torch
from torch import nn

from optimization import MicrobatchGraph, TrainingConfig, make_optimizer, sampling_plan, supervision_loss
from train import batch


class TrainingTests(unittest.TestCase):
    def test_sample_orders(self):
        # SHA-256 of the two-plane NumPy files from the six reference runs.
        expected = {
            (317, 17): "369d3ba5053dd8f81f7e4a5752af0485c35a9189e800c07cb855e8bdfef8462c",
            (317, 29): "6aa22e86a9942fbb8a6f963a12ad3657f6ac9bb77885463e62cd084238f2324a",
            (317, 43): "88b06baf431d27b82e7cc6bae737a4bc6d51d37d6ee8462442034060da37f193",
            (112, 17): "cb6e559d7321d95643b20aeb4d5aa438c1bc33ca8c32016f177f2db7f1e3b7e6",
            (112, 29): "2b9c8de33a819e4ed39552050dd40974a42332cf5ec73e5f4704730035518946",
            (112, 43): "eb4378dd094a3e2172b7dd47dd0c5526020f3edb01a79e404de05d9db97d12b7",
        }
        for (count, seed), checksum in expected.items():
            with self.subTest(count=count, seed=seed):
                plan = sampling_plan(count, seed, TrainingConfig())
                file = io.BytesIO()
                np.save(file, plan.numpy(), allow_pickle=False)
                self.assertEqual(hashlib.sha256(file.getvalue()).hexdigest(), checksum)

    def test_horizontal_flips_and_padding(self):
        images = torch.arange(2 * 3 * 4 * 3, dtype=torch.uint8).reshape(2, 3, 4, 3)
        masks = torch.zeros((2, 3, 4), dtype=torch.uint8)
        masks[:, :, 0] = 255
        masks[:, 1, 1] = 1
        data = images, masks, []
        original = batch(data, torch.arange(2))
        augmented = batch(data, torch.arange(2), torch.tensor([1, 0]))
        for before, after in zip(original, augmented):
            self.assertTrue(torch.equal(before[0].flip(-1), after[0]))
            self.assertTrue(torch.equal(before[1], after[1]))
        self.assertEqual(original[0][..., 0].count_nonzero().item(), 0)
        self.assertEqual(original[2].sum().item(), 18)

    def test_supervision_value_and_gradients(self):
        # Fixed logits include padded pixels adjacent to a positive region.
        logits = torch.linspace(-1.75, 2.25, 4 * 2 * 5 * 7).reshape(4, 2, 5, 7).requires_grad_()
        target = torch.zeros(2, 5, 7)
        target[0, 1:4, 1:3] = 1
        target[1, 0:3, 3:6] = 1
        valid = torch.ones_like(target)
        valid[0, :, 0] = 0
        valid[1, :, 6] = 0
        valid[1, 4, :] = 0
        loss = supervision_loss(logits[:3].unbind(), [logits[3]], target, valid)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 0.9993664026260376, places=6)
        torch.testing.assert_close(
            logits.grad.sum((1, 2, 3)),
            torch.tensor([-0.011909256, 0.014509291, 0.088947691, 0.021321928]),
            rtol=1e-5, atol=1e-7,
        )
        torch.testing.assert_close(
            logits.grad.square().sum((1, 2, 3)),
            torch.tensor([0.00007056142, 0.00028074943, 0.00062295666, 0.00021738920]),
            rtol=1e-5, atol=1e-9,
        )
        self.assertEqual(logits.grad[:, valid == 0].count_nonzero().item(), 0)

    def test_optimizer_groups_and_schedule(self):
        model = nn.Module()
        model.pvt = nn.Linear(3, 2)
        model.head = nn.Linear(2, 1)
        config = TrainingConfig()
        optimizer, schedule = make_optimizer(model, config)
        self.assertIsInstance(optimizer, torch.optim.AdamW)
        self.assertIs(optimizer.param_groups[0]["params"][0], model.head.weight)
        self.assertIs(optimizer.param_groups[1]["params"][0], model.pvt.weight)
        self.assertEqual(optimizer.defaults["weight_decay"], 1e-4)
        self.assertEqual(MicrobatchGraph(model, config).scale, 0.5)
        for epoch in range(20):
            for lr, initial in zip(schedule.get_last_lr(), (1e-3, 1e-4)):
                self.assertAlmostEqual(lr, initial * (1 + math.cos(math.pi * epoch / 20)) / 2)
            optimizer.step()
            schedule.step()


if __name__ == "__main__":
    unittest.main()
