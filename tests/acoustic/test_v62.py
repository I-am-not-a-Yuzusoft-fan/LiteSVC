import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import torch
from litesvc.acoustic import v62_contour, v62_lead as lead, v62_train, v6_hum, v6_pitch


class TestPitchRecovery(unittest.TestCase):
    def test_single_frame_and_syllable_edges_are_bounded(self):
        f = np.full(30, 230.0, np.float32)
        f[[0, 10, 28]] = 460
        f[29] = 0
        audio = np.sin(2 * np.pi * 230 * np.arange(len(f) * 441) / 44100)
        restored = v62_contour.recover(
            f, np.full_like(f, 0.2), np.full_like(f, 230), audio, np.zeros_like(f)
        )
        np.testing.assert_allclose(restored[:-1], 230, atol=1)
        self.assertEqual(restored[-1], 0)

    def test_fallback_joins_weak_returns_in_log_pitch_at_any_key(self):
        f = np.repeat([240.0, 125.0, 260.0], [25, 13, 25])
        q = np.full_like(f, 0.8)
        q[25:38] = 0.1
        out = v62_contour.smooth(f, q)
        self.assertTrue(np.all(np.diff(out) >= 0))
        self.assertAlmostEqual(out[31], np.sqrt(240 * 260))
        np.testing.assert_allclose(v62_contour.smooth(f * 1.35, q), out * 1.35)
        np.testing.assert_array_equal(v62_contour.smooth(f, q, np.ones_like(f)), f)
        np.testing.assert_array_equal(v62_contour.smooth(f, q * 0 + 0.9), f)
        f[32] = 0
        np.testing.assert_array_equal(v62_contour.smooth(f, q), f)

    def test_uncertain_switch_only_changes_four_frames(self):
        f = np.repeat([240.0, 292.0], 20)
        q = np.full_like(f, 0.3)
        out = v62_contour.smooth(f, q)
        np.testing.assert_array_equal(np.flatnonzero(out != f), np.arange(18, 22))
        original_step = np.log2(f[20] / f[19])
        self.assertLess(np.max(abs(np.diff(np.log2(out)))), original_step / 3)
        self.assertTrue((np.diff(out) >= 0).all())
        f[20:] *= 2
        np.testing.assert_array_equal(v62_contour.smooth(f, q), f)

    def test_glides_vibrato_and_long_notes_survive(self):
        for f in (
            np.linspace(150, 380, 100),
            200 + 7 * np.sin(np.arange(100) / 3),
            np.repeat([220.0, 440.0, 220.0], 40),
        ):
            np.testing.assert_array_equal(
                v62_contour.smooth(f, np.full_like(f, 0.1)), f
            )


class TestLead(unittest.TestCase):
    def test_jump_recovery_requires_a_continuing_fundamental(self):
        n = 80
        f = np.full(n, 215.0, np.float32)
        f[25:45] = np.linspace(398, 430, 20)
        phase = np.repeat(f.astype(float), 441).cumsum() * (2 * np.pi / 44100)
        solo = np.sin(phase)
        t = np.arange(n * 441) / 44100
        backing = np.sin(2 * np.pi * 215 * t)
        track = dict(f0=f, confidence=np.full(n, 0.8), ridge=np.full(n, 215.0))
        prob = np.tile([[0.1, 0.8, 0.1], [0.8, 0.1, 0.1]], (n, 1, 1))
        obs = (np.tile([215.0, 430.0], (n, 1)),)

        def select(audio, mask):
            return lead.select(track, obs, prob, np.zeros((n, 42)), mask, audio=audio)[
                0
            ]["f0"]

        np.testing.assert_array_equal(select(solo, np.zeros(n)), f)
        np.testing.assert_array_equal(select(solo + backing, np.ones(n)), f)
        restored = select(solo + backing, np.zeros(n))
        np.testing.assert_allclose(restored, 215, atol=2)
        self.assertEqual(f[44], 430)
        del track["ridge"]
        np.testing.assert_array_equal(select(solo + backing, np.zeros(n)), f)

    def test_synthetic_examples_are_deterministic_and_different(self):
        a = v62_train.sample(np.random.default_rng(65))
        b = v62_train.sample(np.random.default_rng(65))
        for x, y in zip(a, b):
            torch.testing.assert_close(x, y)
        self.assertTrue(torch.isfinite(a[0]).all())
        self.assertEqual(a[0].shape, (480, 42))
        self.assertEqual(a[1].shape, (480, 2))

    def test_lag_matches_previous_sequence_not_future(self):
        rng = np.random.default_rng(6)
        x = np.zeros((800, 2, 12), np.float32)
        x[:400, 0] = rng.uniform(size=(400, 12))
        x[200:600, 1] = x[:400, 0]
        match = lead.delay_attention(x, np.ones(800))
        self.assertGreater(match[320:480, 1].mean(), 0.9)
        self.assertEqual(match[:100, 1].max(), 0)
        self.assertFalse(lead.delay_attention(x, np.zeros(800)).any())

    def test_phone_memory_allows_tempo_drift_but_not_shared_or_reversed_words(self):
        main = np.zeros(200, int)
        rival = np.zeros_like(main)
        main[[20, 31, 44]] = [5, 23, 6]
        rival[[62, 76, 85]] = [5, 23, 6]
        self.assertTrue(lead.token_lag(main, rival, 400)[145])
        self.assertFalse(lead.token_lag(rival, main, 400).any())
        self.assertFalse(lead.token_lag(main + rival, rival, 400).any())
        rival[[62, 76, 85]] = [23, 5, 6]
        self.assertFalse(lead.token_lag(main, rival, 400).any())

    def test_confident_lag_only_in_overlap_and_outside_humming(self):
        n = 100
        f = np.full(n, 220.0)
        f[:10] = 0
        obs = (np.tile([220.0, 275.0], (n, 1)),)
        x = np.ones((n, 2, 21), np.float32)
        x[:20, 1, 2] = 0
        mask = np.zeros(n)
        mask[60:] = 1
        prob = np.tile([[0.1, 0.8, 0.1], [0.5, 0.1, 0.4]], (n, 1, 1))
        track = dict(f0=f, confidence=np.ones(n))
        x[:, :, 8] = 0
        self.assertFalse(
            lead.select(track, obs, prob, x.reshape(n, -1), mask)[0]["competing"].any()
        )
        x[:, 1, 8] = 0.1
        result, stats = lead.select(track, obs, prob, x.reshape(n, -1), mask)
        self.assertGreater(stats["delayed"], 20)
        self.assertFalse(result["competing"][:20].any())
        self.assertFalse(result["competing"][60:].any())
        np.testing.assert_array_equal(result["f0"], f)
        obs[0][:, 1] = 220
        self.assertFalse(
            lead.select(track, obs, prob, x.reshape(n, -1), mask)[0]["competing"].any()
        )

    def test_lead_can_replace_dominant_delayed_voice(self):
        n = 100
        obs = (np.tile([260.0, 330.0], (n, 1)),)
        f = np.full(n, 260.0)
        prob = np.tile([[0.01, 0.02, 0.97], [0.01, 0.98, 0.01]], (n, 1, 1))
        track = dict(f0=f, confidence=np.ones(n))
        mask = np.zeros(n)
        x = np.ones((n, 42), np.float32)
        result, stats = lead.select(track, obs, prob, x, mask)
        np.testing.assert_allclose(result["f0"], 330)
        self.assertEqual(stats["corrected"], 100)
        np.testing.assert_array_equal(result["competing"], 260)
        np.testing.assert_array_equal(track["f0"], 260)

    def test_spectral_mask_protects_lead(self):
        t = np.arange(44100) / 44100
        x = np.sin(2 * np.pi * 220 * t) + 0.4 * np.sin(2 * np.pi * 330 * t)
        track = dict(
            f0=np.full(100, 220),
            competing=np.full(100, 330),
            attenuation=np.full(100, 0.7),
        )
        y = v6_pitch.filter_harmony(x, track)
        ratio = np.abs(np.fft.rfft(y)[[220, 330]] / np.fft.rfft(x)[[220, 330]])
        self.assertGreater(ratio[0], 0.96)
        self.assertLess(ratio[1], 0.4)

    def test_no_song_calibration_and_lyrics_override(self):
        n = 500
        x = np.ones(n * 441, np.float32)
        f = np.repeat([330.0, 392.0, 440.0, 392.0, 330.0], 100)
        track = dict(f0=f, confidence=np.ones(n))
        scores = np.tile([0.0, 0.0, 0.9, 0.8, 0.0, 0.0], (11, 1))
        with (
            TemporaryDirectory() as tmp,
            patch.object(v6_hum, "events", return_value=scores),
            patch.object(v6_hum, "segment_logits", return_value=np.zeros((250, 48))),
        ):
            root = Path(tmp)
            (root / "wordless.npy").write_bytes(b"must never be read")
            mask = v6_hum.detect(x, root, track, None)
            self.assertGreater(mask.sum(), 300)
            guide = torch.ones(n, 4)
            self.assertFalse(v6_hum.detect(x, root, track, guide).any())
            track["f0"][:] = 330
            self.assertFalse(v6_hum.detect(x, root, track, None).any())

    def test_indirect_music_does_not_overwrite_short_lyric_phrases(self):
        ids = np.zeros(70, int)
        ids[[10, 21, 32]] = [17, 4, 5]
        self.assertTrue(v6_hum.protect_words(ids, len(ids))[10:33].all())
        n = 240
        track = dict(f0=np.repeat([210.0, 280.0, 210.0], 80), confidence=np.ones(n))
        events = np.tile([0.0, 0.0, 0.0, 0.9, 0.0, 0.0], (5, 1))
        with (
            patch.object(v6_hum, "events", return_value=events),
            patch.object(v6_hum, "segment_logits", return_value=np.zeros((120, 48))),
        ):
            self.assertFalse(
                v6_hum.detect(np.zeros(n * 441), Path("."), track, None).any()
            )
            events[:, 0] = 0.95
            self.assertTrue(
                v6_hum.detect(np.zeros(n * 441), Path("."), track, None).any()
            )

    def test_bounded_context_matches_whole_sequence(self):
        model = lead.LeadJudge().eval()
        x = np.random.default_rng(6).normal(size=(2250, 42)).astype(np.float32)
        with torch.no_grad():
            reference = model(torch.from_numpy(x)[None])[0].softmax(-1).numpy()
        np.testing.assert_allclose(lead.predict(model, x), reference, atol=1e-5)
