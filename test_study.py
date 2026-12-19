import unittest
import torch
from muon_opt.directions import direction, METHODS, qr_direction
from study import split


def update(x, method, mix=0.25, alpha=0.5):
    return direction(x, dict(method=method, mix=mix, alpha=alpha, ns_steps=5,
                             adjust_lr="match_rms_adamw"))


class StudyTests(unittest.TestCase):
    def test_split(self):
        class Data:
            augment = True
            labels = torch.arange(50000) % 10
        train, val = split(Data())
        self.assertEqual(len(train), 45000)
        self.assertEqual(len(val), 5000)
        self.assertFalse(set(train.indices) & set(val.indices))
        self.assertEqual(val.indices, split(Data())[1].indices)
        self.assertTrue(train.dataset.augment)
        self.assertFalse(val.dataset.augment)

    def test_shapes(self):
        for x in [torch.randn(4, 7), torch.randn(8, 3), torch.diag(torch.tensor([4., 1., 0.]))]:
            for method in METHODS:
                y, _ = update(x, method)
                self.assertEqual(y.shape, x.shape)
                self.assertTrue(y.isfinite().all())
                self.assertEqual(update(torch.zeros_like(x), method)[0].abs().max(), 0)
                if method != "shape":
                    self.assertAlmostEqual(y.square().mean().sqrt().item(), 0.2, places=5)

    def test_qr(self):
        for x in [torch.randn(4, 7), torch.randn(8, 3)]:
            q = qr_direction(x)
            gram = q.T @ q if x.shape[0] > x.shape[1] else q @ q.T
            torch.testing.assert_close(gram, torch.eye(min(x.shape)))
            self.assertGreater((q*x).sum(), 0)

    def test_mixing(self):
        x = torch.randn(7, 4)
        torch.testing.assert_close(update(x, "fixed", 0)[0], update(x, "rms")[0])
        torch.testing.assert_close(update(x, "fixed", 1)[0], update(x, "momentum")[0])
        y, mix = update(x, "adaptive")
        self.assertTrue(0 <= mix <= 0.25)
        torch.testing.assert_close(y, update(x, "fixed", mix.item())[0])
        self.assertGreater(update(torch.diag(torch.tensor([10., 1.])), "adaptive")[1],
                           update(torch.eye(2), "adaptive")[1])

    def test_power(self):
        x = torch.diag(torch.tensor([4., 1., 0.]))
        for a, ratio in [(0, 1), (0.5, 2), (1, 4)]:
            d = update(x, "power", alpha=a)[0].diag()
            self.assertAlmostEqual(float(d[0]/d[1]), ratio)
            self.assertEqual(d[2], 0)


if __name__ == "__main__":
    unittest.main()
