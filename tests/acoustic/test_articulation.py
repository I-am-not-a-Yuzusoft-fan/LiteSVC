import unittest
import torch
from litesvc.acoustic.articulation import (
    Articulation,
    inputs,
    restore,
    retrieve,
    spectrum,
)


class ArticulationTest(unittest.TestCase):
    def test_no_self_retrieval(self):
        c = torch.ones(2, 768)
        bank = torch.cat([c, -c.repeat(4, 1)])
        torch.testing.assert_close(retrieve(c, bank, slice(0, 2)), -c)

    def test_protect_unvoiced_content(self):
        c = torch.ones(2, 768)
        u = inputs(c, torch.tensor([0.0, 0.0, 240.0, 240.0]), torch.zeros(8, 768))
        self.assertGreater(float(u[0].mean()), float(u[-1].mean()))
        self.assertEqual(Articulation()(u[None], torch.zeros(1, 4)).shape, (1, 4, 40))

    def test_no_noise_on_silence_and_exact_bypass(self):
        x = torch.randn(10463) * 0.12
        pred = spectrum(x)[0][:-1]
        f = torch.zeros(len(pred))
        torch.testing.assert_close(restore(x, pred, f, 0, x), x)
        torch.testing.assert_close(restore(x * 0, pred, f, 1, x), x * 0)
        f[5:] = 250
        result = restore(x, pred, f, 1, x)
        self.assertEqual(result.shape, x.shape)
        self.assertTrue(torch.isfinite(result).all())

    def test_clarity_keeps_silence_and_length(self):
        from litesvc.acoustic.articulation import clarity_first

        x = torch.randn(13789) * 0.1
        pred = spectrum(x)[0][:-1]
        f = torch.full((len(pred),), 225.0)
        y = clarity_first(x, pred, f, x[:-100])
        self.assertEqual(x.shape, y.shape)
        self.assertTrue(torch.isfinite(y).all())
        torch.testing.assert_close(clarity_first(x * 0, pred, f, x), x * 0)

    def test_join_does_not_crossfade_the_whole_vowel(self):
        import numpy as np
        from litesvc.acoustic.articulation import join_at_rest

        x = np.ones(88200)
        y = -x
        join_at_rest(x, y)
        self.assertEqual(y[0], 1)
        self.assertEqual(y[-1], -1)
        self.assertLess(np.count_nonzero(abs(y) < 1), 1323)
