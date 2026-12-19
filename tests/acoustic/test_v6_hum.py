import unittest
import numpy as np
import torch

from litesvc.acoustic import v6_hum as hum


class Hum(unittest.TestCase):
    def test_requires_voicing_and_positive_evidence_and_respects_lyrics(self):
        track = dict(f0=np.full(600, 330.0), confidence=np.ones(600))
        track["f0"][200:300] = 0
        blocked = np.zeros(600, bool)
        blocked[420:] = True
        self.assertFalse(hum.regions(track, np.zeros(13), blocked).any())
        mask = hum.regions(track, np.ones(13), blocked)
        self.assertEqual(mask[100], 1)
        self.assertEqual(mask[350], 1)
        self.assertFalse(mask[200:300].any())
        self.assertFalse(mask[420:].any())
        scores = np.zeros(13)
        scores[2] = 0.21
        self.assertFalse(hum.regions(track, scores, blocked).any())

    def test_pitch_preserves_rests_and_real_steps(self):
        f = np.repeat([220.0, 0, 330.0, 440.0], 40)
        f[[12, 96]] = 660
        mask = np.ones_like(f)
        mask[:40] = 0
        result = hum.melody(f, mask)
        self.assertEqual(result[12], 660)
        self.assertAlmostEqual(result[96], 330)
        self.assertAlmostEqual(result[-1], 440)
        self.assertFalse(result[40:80].any())

    def test_trace_follows_louder_continuous_voice_across_short_dropouts(self):
        t = np.arange(3 * 44100) / 44100
        dry = 0.2 * np.sin(2 * np.pi * 440 * t) + 0.08 * np.sin(2 * np.pi * 554 * t)
        dry[44100:88200] = 0
        f = np.full(300, 440.0)
        f[10:14] = 554
        f[40:50] = 0
        f[100:200] = 0
        track = dict(f0=f, confidence=(f > 0).astype(float))
        hum.trace(dry, track, track["confidence"].copy())
        np.testing.assert_allclose(track["f0"][8:90], 440, atol=3)
        self.assertFalse(track["f0"][100:200].any())

    def test_resonance_preserves_lyrics_and_rests(self):
        t = np.arange(3 * 44100) / 44100
        x = (
            np.sin(2 * np.pi * 440 * t) * 0.12 + np.sin(2 * np.pi * 3200 * t) * 0.1
        ).astype(np.float32)
        mask = np.zeros(300, np.float32)
        mask[100:200] = 1
        y = hum.resonance(x, mask)
        np.testing.assert_array_equal(y[:40000], x[:40000])
        np.testing.assert_array_equal(y[-40000:], x[-40000:])
        self.assertLess(
            np.std(np.diff(y[50000:80000])), np.std(np.diff(x[50000:80000])) * 0.5
        )
        self.assertEqual(y.dtype, x.dtype)

    def test_anchor_and_no_anchor(self):
        self.assertIsNone(hum.prototype([]))
        g = torch.zeros(40, 4)
        g[:, 0] = hum.VOCAB["N"]
        g[:, 1] = 1
        x = torch.ones(40, 768)
        anchor = hum.prototype(
            [(None, None, None, torch.ones(40), None, x, g, None)] * 4
        )
        torch.testing.assert_close(anchor, x[0])
        weight = torch.zeros(40)
        weight[10:20] = 1
        y = hum.sustain(x[None] * 0, weight, anchor)
        self.assertAlmostEqual(y[0, 15, 0].item(), 0.92)
        self.assertFalse(y[:, 20:].any())
        torch.testing.assert_close(hum.sustain(x[None], weight, None), x[None])
