import unittest

import numpy as np
import torch

from litesvc.acoustic import v6_content as content
from litesvc.acoustic import v6_pitch as pitch
from litesvc.acoustic.v6 import Singer
from litesvc.acoustic.v6_harmonic import HarmonicCritic, mask


class Content(unittest.TestCase):
    def test_lookup_excludes_own_recording_and_ignores_channel_bias(self):
        c = torch.randn(22, 768)
        other = torch.full_like(c, 4)
        f = torch.ones(45)
        q, ref, clean = content.align(
            c, f, content.dictionary([c, other]), slice(0, len(c))
        )
        torch.testing.assert_close(
            q, content.keys(c)[torch.arange(len(f)) * len(c) // len(f)]
        )
        torch.testing.assert_close(ref, torch.full_like(clean, 4))
        torch.testing.assert_close(content.keys(c + torch.randn(768)), content.keys(c))

    def test_only_target_units_and_learned_prediction_can_reach_decoder(self):
        bank = content.dictionary([torch.randn(48, 768), torch.randn(48, 768)])
        model = Singer(role_content=True).eval()
        model.role_units.calibrate(bank)
        f = torch.full((1, 36), 220.0)
        c, w, ref = torch.randn(3, 1, 36, 768)
        dyn = torch.randn(1, 36, 7)
        args = (c, w, ref, f, dyn)
        u, *_, prediction = model(*args, retrieval=0, return_content=True)
        torch.testing.assert_close(u, prediction)
        torch.testing.assert_close(u, model(c, w, ref + 10, f, dyn, retrieval=0)[0])
        self.assertFalse(torch.allclose(u, model(*args)[0]))
        model.role_units.supervision(prediction, ref).backward()
        self.assertGreater(model.vec[1].weight.grad.norm(), 0)
        new = Singer(role_content=True)
        new.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(new.eval()(*args)[0], model(*args)[0])
        legacy = Singer()
        self.assertFalse(hasattr(legacy, "role_units"))
        with self.assertRaises(RuntimeError):
            legacy.load_state_dict(model.state_dict())

    def test_harmonic_min_pool_backpropagates_only_on_reliable_runs(self):
        critic = HarmonicCritic()
        optimizer = torch.optim.Adam(critic.parameters())
        f = torch.full((2, 32), 220.0)
        confidence = torch.ones_like(f)
        confidence[1] = 0.05
        weight, valid = mask(f, confidence, torch.tensor([220.0, 330.0, 440.0]))
        torch.testing.assert_close(weight[0, 0, [0, 2]], torch.ones(2))
        self.assertLess(weight[0, 0, 1], 0.01)
        self.assertFalse(valid[1].any())
        real = torch.randn(2, 32 * 400) * 0.05
        fake = torch.randn_like(real, requires_grad=True)
        before = next(critic.parameters()).detach().clone()
        loss = critic.update(optimizer, real, fake, f, confidence)
        self.assertIsNone(fake.grad)
        self.assertFalse(torch.equal(before, next(critic.parameters())))
        loss.backward()
        self.assertTrue(torch.isfinite(fake.grad).all())
        self.assertGreater(fake.grad[0].abs().sum(), 0)
        self.assertEqual(fake.grad[1].abs().sum(), 0)
        before = next(critic.parameters()).detach().clone()
        loss = critic.update(optimizer, real, fake, f * 0, confidence)
        self.assertEqual(loss.item(), 0)
        torch.testing.assert_close(before, next(critic.parameters()))

    def test_reject_secondary_but_keep_shared_harmonics_and_rests(self):
        n = 456
        t = np.arange(n * 441) / 44100
        lead, other = 300, 400
        a, b, shared = [np.sin(2 * np.pi * t * k) for k in [lead, other, 1200]]
        x = a + b * 0.5 + shared * 0.2
        rivals = np.full(n, other)
        rivals[:50] = 0
        y = pitch.filter_harmony(x, {"f0": np.full(n, lead), "competing": rivals})
        np.testing.assert_array_equal(x[: 40 * 441], y[: 40 * 441])
        window = slice(380 * 441, 420 * 441)

        def ratio(z):
            return (y[window] @ z[window]) / (x[window] @ z[window])

        self.assertGreater(ratio(a), 0.96)
        self.assertGreater(ratio(shared), 0.92)
        self.assertLess(ratio(b), 0.6)
        self.assertIs(x, pitch.filter_harmony(x, {}))

    def test_competitor_requires_both_sources_across_multiple_frames(self):
        scores = np.zeros((30, 360))
        scores[:, 245] = 0.92
        scores[1:4, 270] = 0.2
        scores[7:20, 270] = 0.2
        h = np.ones_like(scores)
        f = np.full(30, pitch.HZ[245])
        alt = pitch.secondary(scores, h, f, np.ones(30))
        self.assertFalse(alt[:7].any())
        self.assertTrue((alt[7:20] > 0).all())
        self.assertFalse(alt[20:].any())
