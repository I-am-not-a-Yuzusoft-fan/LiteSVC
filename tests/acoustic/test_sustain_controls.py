import unittest
import numpy as np
import torch

from litesvc.acoustic import sustain
from litesvc.acoustic.singing import steady_notes


class SustainControls(unittest.TestCase):
    def test_slide_and_silence(self):
        f = np.r_[np.linspace(220, 440, 90), np.zeros(4), np.linspace(530, 250, 80)]
        y, hold, strength = sustain.contour(f, np.linspace(0.9, 0.05, len(f)))
        np.testing.assert_allclose(y, f, rtol=1e-6)
        self.assertFalse(strength[90:94].any())
        self.assertFalse(hold[90:94].any())

    def test_confidence_and_roughness(self):
        t = np.arange(100) / 100
        f = 440 * np.exp2(32 * np.sin(2 * np.pi * 13 * t) / 1200)
        base = steady_notes(f)[0]
        y, _, strength = sustain.contour(f, np.linspace(0.6, 0.05, 100))
        self.assertLess(np.diff(y).std(), np.diff(base).std())
        self.assertLess(strength[-1], strength[0])

    def test_retrieval_keeps_consonants(self):
        raw = torch.ones(60, 16)
        ref = raw.clone()
        ref[::2] += 1
        hz = torch.full((60,), 440.0)
        hz[:10] = 0
        y, _ = sustain.reference(
            raw, ref, hz, np.ones(60) * (hz.numpy() > 0), np.ones(60)
        )
        torch.testing.assert_close(y[:10], ref[:10])
        self.assertLess(y[20:].std(), ref[20:].std())

    def test_level_control(self):
        t = np.arange(44100) / 44100
        dry = np.sin(2 * np.pi * 350 * t)
        part = dry * (1 + 0.35 * np.sin(2 * np.pi * 6 * t))
        out = sustain.envelope(part, dry, np.ones_like(t), np.ones(100), np.ones(100))

        def spread(x):
            return x.reshape(-1, 441).std(axis=1)[10:-10].std()

        self.assertLess(spread(out), 0.6 * spread(part))
