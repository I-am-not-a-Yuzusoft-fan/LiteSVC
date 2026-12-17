import unittest

import torch

from litesvc.acoustic.articulation import transition_weight, envelope_decoder


class Transitions(unittest.TestCase):
    def test_content_boundary_without_pitch_or_voicing_change(self):
        content = torch.eye(2).repeat_interleave(10, dim=0)
        edge = transition_weight(content, torch.full((40,), 300.0))
        self.assertEqual(edge.shape, (40,))
        self.assertGreater(float(edge[19]), 0.65)
        self.assertEqual(float(edge[:10].max()), 0)
        self.assertEqual(float(edge[-10:].max()), 0)

    def test_voicing_break_but_not_pitch_change(self):
        f = torch.cat(
            [torch.full((12,), 220.0), torch.full((12,), 440.0), torch.zeros(11)]
        )
        edge = transition_weight(torch.ones(17, 3), f)
        self.assertEqual(float(edge[:18].max()), 0)
        self.assertGreater(float(edge[24]), 0.95)
        self.assertTrue(((edge >= 0) & (edge <= 1)).all())
        self.assertEqual(transition_weight(torch.ones(1, 4), f[:1]).shape, (1,))

    def test_direct_path_rejects_spectral_bleed_on_attack(self):
        t = torch.arange(44100) / 44100
        a = torch.sin(2 * torch.pi * 500 * t)
        b = torch.sin(2 * torch.pi * 1500 * t)
        reference = 0.05 * a + 0.01 * b
        voice = 0.01 * a + 0.05 * b
        hold = torch.ones(101)
        old = envelope_decoder(reference, voice, hold)
        edges = torch.zeros(101)
        edges[40:60] = 1
        y = envelope_decoder(reference, voice, hold, edges)
        torch.testing.assert_close(old[:12000], y[:12000])
        span = slice(19000, 24000)
        self.assertLess((y - voice)[span].norm(), 0.25 * (old - voice)[span].norm())
        torch.testing.assert_close(
            envelope_decoder(reference, voice * 0, hold, edges), voice * 0
        )
