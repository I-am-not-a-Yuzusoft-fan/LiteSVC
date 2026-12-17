import unittest
import torch
from litesvc.acoustic.articulation import (
    Articulation,
    inputs,
    diction_units,
    fuse_diction,
    restore,
    retrieve,
    spectrum,
)


class ArticulationTest(unittest.TestCase):
    def test_diction_preserves_carrier_silence_and_length(self):
        import numpy as np

        base = np.ones(2400, np.float32)
        silent = np.zeros_like(base)
        np.testing.assert_array_equal(fuse_diction(base, silent), silent)
        np.testing.assert_array_equal(fuse_diction(base[:32], silent[:32]), silent[:32])
        with self.assertRaises(ValueError):
            fuse_diction(base, silent[:32])

    def test_diction_transfers_envelope_without_copying_reference_phase(self):
        import numpy as np

        t = np.arange(44100) / 44100
        low, mid, high = [np.sin(2 * np.pi * f * t) for f in (600, 1400, 6500)]
        base = (0.1 * low + 0.01 * mid).astype(np.float32)
        carrier = (0.06 * (low + mid + high)).astype(np.float32)
        y = fuse_diction(base, carrier)
        np.testing.assert_allclose(y, fuse_diction(-base, carrier), atol=1e-6)
        self.assertEqual(y.shape, base.shape)
        spec = abs(np.fft.rfft(y))
        self.assertGreater(spec[600], 3 * spec[1400])
        self.assertGreater(spec[6500], 0.9 * abs(np.fft.rfft(carrier))[6500])

    def test_diction_preserves_onsets_and_transfers_stable_colour(self):
        c = torch.eye(2).repeat_interleave(10, dim=0)
        raw = c.repeat_interleave(2, dim=0)
        f = torch.full((len(raw),), 220.0)
        f[4:8] = 0
        units = diction_units(c, f, raw + 0.3)
        torch.testing.assert_close(units[4:8], raw[4:8])
        torch.testing.assert_close(units[18:22], raw[18:22])
        torch.testing.assert_close(units[-5:], raw[-5:] + 0.3)

    def test_diction_handles_single_content_frame(self):
        c = torch.ones(1, 2)
        torch.testing.assert_close(
            diction_units(c, torch.zeros(3), torch.zeros(3, 2)), c.expand(3, 2)
        )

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
