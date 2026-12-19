"""Synthetic counterfactuals for the V6.4 acoustic path."""

import unittest
import torch
from unittest.mock import patch
from litesvc.acoustic import v64_phone as phone
from litesvc.acoustic.v6 import Singer
from litesvc.acoustic.v6_lyrics import VOCAB, timed_phones
from litesvc.acoustic.v63_review import retry
import numpy as np


class Articulation(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        self.guide = timed_phones("0.03 0.11 d\n0.11 0.18 a\n0.18 0.25 a", 30)
        self.logits = torch.zeros(15, phone.N)
        self.logits[3, VOCAB["k"]] = 6
        self.g = phone.condition(self.guide, self.logits)

    def test_condition_uses_ctc_centres_and_does_not_fill_gaps(self):
        self.assertEqual(self.g.shape, (30, 6 + phone.N))
        self.assertTrue(torch.equal(self.g[:, :4], self.guide))
        self.assertEqual(int(self.g[7, 6:].argmax()), VOCAB["k"])
        self.assertTrue((self.g[[7, 14, 21], 5] == 0).all())
        self.assertLess(self.g[20, 5], 0)
        self.assertFalse(self.g[25:, 4:].any())
        self.assertFalse(phone.condition(torch.zeros_like(self.guide), None).any())

    def test_phone_reaches_both_prediction_and_decoder_and_can_abstain(self):
        net = Singer(role_content=True).eval()
        c, w, ref = torch.randn(3, 1, 30, 768)
        args = (c, w, ref, torch.full((1, 30), 300.0), torch.randn(1, 30, 7))
        base = net(*args, return_content=True)
        net.articulation = phone.PhoneAdapter().eval()
        muted = self.g.clone()
        muted[:, 1] = 0
        silent = net(*args, muted[None], return_content=True)
        for a, b in zip(base, silent, strict=True):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        changed = self.g.clone()
        changed[3:11, 0] = VOCAB["k"]
        src = net(*args, self.g[None], return_content=True)
        dst = net(*args, changed[None], return_content=True)
        for i in (0, -1):
            self.assertGreater(
                float((src[i][:, 3:11] - dst[i][:, 3:11]).abs().mean()), 1e-5
            )
            torch.testing.assert_close(src[i][:, -4:], dst[i][:, -4:])
        loss = src[0].square().mean()
        loss.backward()
        for layer in (
            net.articulation.before,
            net.articulation.after,
            net.articulation.kv,
        ):
            self.assertGreater(layer.weight.grad.norm(), 0)
        with self.assertRaisesRegex(ValueError, "expanded"):
            net(*args, self.guide[None])

    def test_role_anchor_has_no_cross_character_or_heldout_fallback(self):
        net = Singer(role_content=True)
        adapter = phone.PhoneAdapter()
        row = [None] * 5 + [torch.ones(30, 768), self.g]
        adapter.calibrate([row], net.role_units)
        self.assertFalse(adapter.centroids[VOCAB["k"]].any())
        self.assertTrue((adapter.centroids[VOCAB["d"]] > 0).all())
        row[5].neg_()
        adapter.calibrate([row], net.role_units)
        self.assertTrue((adapter.centroids[VOCAB["d"]] < 0).all())

    def test_critic_uses_nonblank_rival_only_when_real_resolves_it(self):
        g = self.g[None]
        fake = torch.zeros(1, 30, phone.N)
        fake[..., 0] = 10
        fake[..., VOCAB["k"]] = 2
        fake.requires_grad_()
        real = fake.detach().clone()
        self.assertEqual(phone.margin(fake, real, g), 0)
        real[:, 7, VOCAB["d"]] = 5
        loss = phone.margin(fake, real, g)
        self.assertGreater(loss, 0)
        loss.backward()
        self.assertLess(fake.grad[0, 7, VOCAB["d"]], 0)
        self.assertGreater(fake.grad[0, 7, VOCAB["k"]], 0)
        self.assertFalse(fake.grad[0, :, 0].any())

    def test_humming_and_inactive_tail_override_text_and_posterior(self):
        from litesvc.acoustic import v63_activity as act, v63_phrase as phrase

        logits = np.zeros((45, phone.N), np.float32)
        logits[:, 0] = 10
        logits[[5, 17, 35], VOCAB["d"]] = 20
        timeline = dict(
            f0=np.full(90, 320, np.float32),
            lead_gain=np.ones(90, np.float32),
            activity=np.eye(7)[np.full(90, act.HOLD)],
            attenuation=np.ones(90, np.float32),
        )
        hum = np.zeros(90)
        hum[26:56] = 1
        timeline["lead_gain"][60:] = 0
        lyrics = timed_phones("0.0 0.20 d\n0.20 0.50 d\n0.50 0.90 d", 90)
        with patch("litesvc.acoustic.v6_lyrics.segment_logits", return_value=logits):
            guide, focus, targets = phrase.controls(
                np.zeros(90 * 441), timeline, hum, None, lyrics, False, v64=True
            )
        self.assertGreater(guide[11, 1], 0)
        self.assertEqual(guide.shape[1], phone.N + 6)
        for i in (35, 71):
            self.assertFalse(guide[i, 1])
            self.assertFalse(guide[i, 4:].any())
            self.assertEqual(focus[i], 0)
            self.assertEqual(targets[i], 0)

    def test_one_retry_reuses_pitch_and_rng_and_keeps_rejected_wave(self):
        from unittest.mock import Mock

        f = torch.full((30,), 300.0)
        alt = Mock(return_value=torch.zeros(1, 30, 768))
        state = torch.get_rng_state()
        wave = torch.rand(1, 30 * 400)
        primary = wave[0].numpy()
        after = torch.get_rng_state()

        def decode(net, units, pitch):
            torch.testing.assert_close(pitch[0], f)
            generated = torch.rand(1, 30 * 400)
            torch.testing.assert_close(generated, wave)
            return generated

        with patch("litesvc.acoustic.v63_review.evidence", return_value=np.zeros(30)):
            out = retry(
                primary,
                alt,
                f,
                None,
                self.g[:, 3].numpy(),
                np.ones(30),
                None,
                [1],
                decode,
                state,
            )
        alt.assert_called_once_with()
        self.assertIs(out, primary)
        self.assertTrue(torch.equal(after, torch.get_rng_state()))

    def test_high_confidence_does_not_trigger_a_retry(self):
        with patch("litesvc.acoustic.v63_review.evidence", return_value=np.ones(30)):
            wave = np.ones(30 * 400, np.float32)
            out = retry(
                wave,
                lambda: self.fail("unexpected retry"),
                None,
                None,
                self.g[:, 3].numpy(),
                np.ones(30),
                None,
                [1],
                None,
                None,
            )
            self.assertIs(out, wave)
