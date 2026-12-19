import unittest

import numpy as np
import torch

from litesvc.acoustic import v63_activity as act, v63_phrase as phrase, v6_loss


class TestPhrase(unittest.TestCase):
    def setUp(self):
        n = 120
        self.f = np.full(n, 380.0, np.float32)
        self.gain = np.ones_like(self.f)
        self.hum = np.zeros_like(self.f)
        self.events = np.eye(7)[np.full(n, act.HOLD)]
        self.ridge = self.f.copy()
        t = np.arange(441 * n) / 44100
        self.audio = np.sin(2 * np.pi * 380 * t) + 0.6 * np.sin(2 * np.pi * 262 * t)

    def fix(self):
        return phrase.correct_notes(
            self.audio, self.f, self.ridge, self.events, self.hum, self.gain
        )

    def test_four_frame_low_lock_over_continuing_louder_peak(self):
        self.f[52:56] = [268, 264, 262, 256]
        self.assertLess(abs(self.fix()[52:56] - 380).max(), 8)
        self.hum[52:56] = 1
        np.testing.assert_array_equal(self.fix(), self.f)

    def test_no_bridge_without_independent_support(self):
        self.f[50:54] = 260
        self.ridge[:] = self.f
        np.testing.assert_array_equal(self.fix(), self.f)
        self.ridge[:] = 380
        self.audio = np.sin(2 * np.pi * 260 * np.arange(len(self.audio)) / 44100)
        np.testing.assert_array_equal(self.fix(), self.f)

    def test_real_pitch_change_and_unvoiced_pause(self):
        self.f[54:62] = 0
        self.f[62:] = 266
        np.testing.assert_array_equal(self.fix(), self.f)

    def test_old_line_has_to_continue_acoustically_to_the_end(self):
        self.gain[84:] = 0
        self.f[84:] = 0
        self.f[65:84] = 262
        self.assertLess(abs(self.fix()[65:84] - 380).max(), 7)
        self.events[66] = np.eye(7)[act.ATTACK]
        np.testing.assert_array_equal(self.fix(), self.f)

    def test_phone_detail_preserves_static_frames_and_ignores_channel_offset(self):
        units = torch.randn(1, 100, 768)
        bank = torch.randn(32, 1536)
        proj = phrase.projection(bank)
        weight = torch.zeros(1, 100)
        weight[:, 40:60] = 1
        raw = torch.randn(100, 768)
        z = phrase.detail(units, raw, proj, weight)
        self.assertTrue(torch.equal(z[:, :32], units[:, :32]))
        self.assertFalse(torch.equal(z[:, 45], units[:, 45]))
        torch.testing.assert_close(phrase.detail(units, raw + 1, proj, weight), z)
        torch.testing.assert_close(
            phrase.merge(raw, raw + 1, np.zeros(201, np.float32)), raw
        )

    def test_melisma_does_not_override_a_protected_hum_or_force_text(self):
        from unittest.mock import patch
        from litesvc.acoustic.v6_lyrics import SYMBOLS

        track = dict(
            f0=self.f.copy(),
            activity=self.events,
            lead_gain=self.gain,
            attenuation=np.ones(len(self.f), np.float32),
        )
        track["f0"][60:] = 320
        scores = np.zeros((60, len(SYMBOLS)))
        scores[:, 0] = 9
        scores[[8, 19, 36], [11, 4, 18]] = 18
        guide = torch.zeros(len(self.f), 4)
        guide[:, 0] = 12
        guide[:, 1] = 1
        self.hum[60:] = 1
        with patch("litesvc.acoustic.v6_lyrics.segment_logits", return_value=scores):
            hint, protection, tokens = phrase.controls(
                self.audio, track, self.hum, None, guide, False
            )
        self.assertEqual(int(hint[17, 0]), 11)
        self.assertGreater(protection[17], 0.7)
        self.assertGreater(tokens[17], 0)
        self.assertFalse(tokens[60:].any())
        self.assertFalse(protection[60:].any())
        self.assertFalse(hint[60:, 1].any())

    def test_retry_can_only_replace_an_aligned_improvement(self):
        from litesvc.acoustic.v63_review import review
        from litesvc.acoustic.v6_tone import spectrum

        ref = spectrum(self.audio)[0]
        tokens = np.zeros_like(self.f)
        tokens[[23, 31, 40]] = [12, 5, 14]
        before = (tokens > 0) * 0.1
        after = (tokens > 0) * 0.7

        def decision(wave):
            return review(self.audio, wave, before, after, tokens, self.gain, ref)

        self.assertGreater(decision(self.audio)[30], 0.9)
        self.assertFalse(decision(2 * self.audio).any())
        self.gain[:] = 0
        self.assertFalse(decision(self.audio).any())

    def test_air_after_close_cannot_reopen_a_low_harmony(self):
        self.gain[43:52] = 0
        self.f[43:52] = 0
        self.f[52:67] = np.linspace(228, 178, 15)
        self.events[52:67] = np.eye(7)[act.AIR]
        self.events[67:70] = np.eye(7)[act.ATTACK]
        out = self.fix()
        self.assertTrue((out[52:67] == 0).all())
        self.assertTrue((out[67:] == 380).all())
        self.assertTrue((self.gain[52:67] == 1).all())

    def test_frozen_readback_only_supervises_labelled_audio(self):
        real = torch.zeros(1, 36, 48, requires_grad=True)
        fake = torch.zeros_like(real, requires_grad=True)
        guide = torch.zeros(1, 36, 4)
        self.assertEqual(v6_loss.phone_edges(fake, real, guide), 0)
        with torch.no_grad():
            real[0, 5, 12] = 8
            real[0, 28, 14] = 8
            guide[0, [5, 28], 1] = 1
            guide[0, [5, 28], 3] = torch.tensor([12.0, 14.0])
        loss = v6_loss.phone_edges(fake, real, guide)
        self.assertGreater(loss, v6_loss.phone_edges(real, real, guide))
        loss.backward()
        self.assertIsNone(real.grad)
        self.assertTrue(torch.isfinite(fake.grad).all())
        self.assertGreater(fake.grad.abs().sum(), 0)
