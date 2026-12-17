import unittest

import numpy as np
import torch

from litesvc.acoustic.articulation import envelope_decoder
from litesvc.acoustic.singing import steady_notes


class SustainedNotes(unittest.TestCase):
    def test_repeated_wobble_at_different_keys(self):
        t = np.arange(180) / 100
        for hz in [165, 440, 660]:
            x = hz * 2 ** (80 * np.sin(2 * np.pi * 6 * t) / 1200)
            y, hold = steady_notes(x)
            cents = 1200 * np.log2(y[20:-20] / hz)
            self.assertLess(cents.std(), 22)
            self.assertLess(abs(cents.mean()), 4)
            self.assertGreater(cents.std(), 3)
            self.assertGreater(hold.mean(), 0.8)

    def test_keep_slides_short_notes_and_rests(self):
        x = np.r_[
            np.linspace(240, 460, 90),
            np.zeros(5),
            np.full(12, 220.0),
            np.full(30, 440.0),
            np.full(40, 660.0),
        ]
        y, hold = steady_notes(x)
        np.testing.assert_allclose(y, x)
        self.assertFalse(hold[90:107].any())
        for n in (0, 1, 4):
            np.testing.assert_array_equal(steady_notes(x[:n])[0], x[:n])

    def test_pitch_repair_is_optional_and_does_not_voice_consonants(self):
        x = np.r_[np.full(30, 620.0), 310, 270, 260, 0, 0, np.full(28, 622.0)]
        y, _ = steady_notes(x)
        self.assertTrue((y[30:33] > 615).all())
        np.testing.assert_array_equal(y == 0, x == 0)
        np.testing.assert_allclose(steady_notes(x, False)[0], x)

    def test_gain_smoothing_only_on_holds(self):
        t = torch.arange(44100) / 44100
        x = torch.sin(2 * torch.pi * 370 * t)
        y = x * (1 + 0.45 * torch.sin(2 * torch.pi * 8 * t))
        direct = envelope_decoder(y, x)
        torch.testing.assert_close(envelope_decoder(y, x, torch.zeros(101)), direct)
        steady = envelope_decoder(y, x, torch.ones(101))

        def level(audio):
            return audio.view(-1, 441).square().mean(1).sqrt()[10:-10].std()

        self.assertLess(level(steady), level(direct) * 0.6)
        torch.testing.assert_close(envelope_decoder(y, x * 0, torch.ones(101)), x * 0)
