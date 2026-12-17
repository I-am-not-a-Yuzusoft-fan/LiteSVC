import unittest
import numpy as np
import torch

from litesvc.acoustic.phones import compress, presence


class PhonesTest(unittest.TestCase):
    def test_only_vowel_spans_pool(self):
        x = torch.eye(10)
        t = torch.arange(10) * 0.01
        z = compress(x, t, np.array([0.02, 0.07]), np.array([11, 4]))
        torch.testing.assert_close(x[:5], z[:5])
        torch.testing.assert_close(
            z[5:], torch.tensor([[0.0] * 5 + [1 / 5**0.5] * 5] * 5)
        )
        torch.testing.assert_close(compress(x, t, np.array([]), np.array([])), x)

    def test_long_notes_and_distant_blanks(self):
        x = torch.eye(30)
        z = compress(x, torch.arange(30) * 0.01, np.array([0.01]), np.array([5]))
        self.assertEqual(z[0, 9], 0)
        torch.testing.assert_close(z[-1], x[-1])

    def test_presence_preserves_rest_and_lifts_articulation_band(self):
        t = np.arange(44100) / 44100
        x = 0.05 * (np.sin(2 * np.pi * 300 * t) + np.sin(2 * np.pi * 4000 * t))
        y = presence(x)
        gain = np.abs(np.fft.rfft(y)[[300, 4000]] / np.fft.rfft(x)[[300, 4000]])
        self.assertAlmostEqual(gain[0], 1, places=2)
        self.assertGreater(gain[1], 1.3)
        np.testing.assert_array_equal(presence(x * 0), x * 0)

    def test_protect_uses_only_synthetic_audio(self):
        from litesvc.acoustic.phones import protect_attacks

        t = np.arange(44100) / 44100
        x = 0.1 * np.sin(2 * np.pi * 6100 * t)
        y = protect_attacks(x, x * 0, 0.9)
        self.assertGreater(y.std(), x.std() * 0.8)
        self.assertFalse(protect_attacks(x * 0, x * 0, 0.9).any())

    def test_independent_scoring_excludes_matching_segment(self):
        from litesvc.acoustic.singer_eval import compare

        x = np.eye(2).repeat(2, axis=0)
        scores = compare(x[:1], x, x, [0, 2, 18, 20])
        self.assertEqual(scores["scores"], [0.5, 0.0])
