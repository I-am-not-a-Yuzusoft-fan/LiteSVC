import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from litesvc.acoustic import v63_activity as act, v63_lead as lead, v63_train


class TestActivity(unittest.TestCase):
    def test_delayed_phones_require_independent_events_and_consistent_timing(self):
        x = np.zeros((164, 48), np.float32)
        x[:, 0] = 9
        x[[14, 33, 49], [4, 7, 12]] = 14
        y = np.roll(x, 65, axis=0)
        levels = np.ones(len(x))
        lag = lead.delayed_phones(x, y, levels, levels * 0.2)
        self.assertGreater(lag[95], 0.95)
        self.assertFalse(lag[:66].any())
        self.assertFalse(lead.delayed_phones(x + y, y, levels, levels).any())
        self.assertFalse(lead.delayed_phones(x, y[::-1], levels, levels).any())

    def test_procedural_data_is_role_independent(self):
        x, parts, states = v63_train.sample(np.random.default_rng(41))
        repeat = v63_train.sample(np.random.default_rng(41))
        self.assertEqual(x.shape, (480, 50))
        self.assertEqual(parts.shape, (480, 2))
        self.assertTrue(torch.isfinite(x).all())
        for a, b in zip((x, parts, states), repeat):
            torch.testing.assert_close(a, b)
        self.assertTrue((states == act.RELEASE).any())

    def test_mono_is_distinguished_from_spatial_evidence(self):
        x = np.ones(1600, np.float32)
        a = act.evidence(x, None, 10)
        b = act.evidence(x, np.zeros_like(x), 10)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(a[:, 5].any())
        self.assertTrue(act.evidence(x, 0.25 * x, 10)[:, 5].all())

    def test_prediction_has_no_inference_seam(self):
        x = np.random.default_rng(3).normal(size=(2400, 50)).astype(np.float32)
        model = act.ActivityJudge().eval()
        with torch.inference_mode():
            expected = model(torch.from_numpy(x)[None])
        with TemporaryDirectory() as folder:
            torch.save(
                dict(format=act.FORMAT, weights=model.state_dict()),
                Path(folder) / act.WEIGHTS,
            )
            for y, ref in zip(act.predict(Path(folder), x), expected):
                np.testing.assert_allclose(y, ref[0].softmax(-1).numpy(), atol=2e-5)

    def test_memory_follows_part_not_rank(self):
        hz = np.array(
            [[210, 290], [214, 295], [291, 211], [293, 215], [310, 390]], float
        )
        band = np.ones((5, 2, 12))
        prob = np.zeros((5, 2))
        prob[0, 1] = 1
        trace = lead.track_memory(hz, band, prob)
        self.assertGreater(trace[2, 0], 0.8)
        self.assertEqual(trace[2, 1], 0)
        self.assertEqual(trace[4, 1], 0)


class TestRelease(unittest.TestCase):
    def setUp(self):
        n = 130
        self.hz = np.tile([220.0, 293.0], (n, 1))
        self.f = self.hz[:, 0].copy()
        self.prob = np.tile([[0.0, 0.95, 0.05], [0.0, 0.01, 0.99]], (n, 1, 1))
        self.state = np.eye(7)[np.full(n, act.HOLD)]
        self.space = np.zeros((n, 8))
        self.hum = np.zeros(n)

    def predict(self):
        h = lead.track_memory(
            self.hz, np.ones((len(self.f), 2, 12)), self.prob[:, :, 2]
        )
        return lead.cleanup(
            self.f, self.hz, h, self.prob, self.prob, self.state, self.space, self.hum
        )

    def test_backing_cannot_inherit_an_ended_note(self):
        self.f[55:90] = 293
        self.space[55:90, 0] = -1.7
        self.state[61:90] = np.eye(7)[act.BACKING]
        self.state[90:94] = np.eye(7)[act.ATTACK]
        pitch, gain, rerouted, off = self.predict()
        self.assertTrue(rerouted[55:61].all())
        np.testing.assert_allclose(pitch[:61], 220)
        self.assertTrue(off[64:80].all())
        self.assertEqual(pitch[70], 0)
        self.assertEqual(gain[70], 0)
        self.assertTrue((gain[90:] == 1).all())
        self.assertTrue((np.diff(gain[50:70]) <= 0).all())
        self.assertTrue((np.diff(gain[70:94]) >= 0).all())
        self.assertTrue((self.f[55:90] == 293).all())

    def test_mono_room_tail_and_breath(self):
        self.state[55:] = np.eye(7)[act.ROOM]
        self.space[55:, 0] = -4
        self.f[80:88] = 0
        self.state[80:88] = np.eye(7)[act.AIR]
        self.hum[105:] = 1
        pitch, gain, _, _ = self.predict()
        self.assertEqual(pitch[70], 0)
        self.assertTrue((gain[80:88] == 1).all())
        self.assertTrue((gain[105:] == 1).all())
        self.assertTrue((pitch[105:] == 220).all())

    def test_vowel_has_time_to_decay_without_sustaining_into_reverb(self):
        self.state[55:] = np.eye(7)[act.ROOM]
        self.space[55:, 0] = -4
        pitch, gain, _, _ = self.predict()
        self.assertEqual(gain[55], 1)
        self.assertEqual(pitch[56], 220)
        self.assertEqual(gain[70], 0)
        self.assertEqual(pitch[70], 0)

    def test_quiet_broadband_breath_overrides_room_label(self):
        self.state[55:] = np.eye(7)[act.ROOM]
        self.space[55:, 0] = -4
        self.f[80:88] = 0
        self.space[80:88, 2] = 0.8
        pitch, gain, _, _ = self.predict()
        self.assertTrue((gain[80:88] == 1).all())
        self.assertTrue((pitch[80:88] == 0).all())

    def test_incomplete_last_frame_remains_closed(self):
        x = np.ones(441000 + 135)
        self.assertFalse(lead.envelope(x, np.zeros(1000)).any())

    def test_weak_solo_glide_is_not_silenced(self):
        self.space[:, 0] = -3
        self.space[:, 3] = 0.8
        self.f[:] = np.linspace(170, 410, len(self.f))
        self.state[60:62] = np.eye(7)[act.ROOM]
        pitch, gain, _, _ = self.predict()
        np.testing.assert_array_equal(pitch, self.f)
        np.testing.assert_array_equal(gain, 1)

    def test_envelope_is_continuous_across_blocks(self):
        gain = np.ones(1060, np.float32)
        gain[998:1005] = np.linspace(1, 0, 7)
        gain[1005:] = 0
        y = np.ones(len(gain) * 441 + 200, np.float32)
        result = lead.envelope(y, gain)
        np.testing.assert_allclose(
            result,
            np.interp(np.arange(len(y)) / 441, np.arange(len(gain)), gain),
            atol=1e-6,
        )
        self.assertTrue((y == 1).all())

    def test_retrieval_is_held_only_on_voiced_fade(self):
        gain = np.array([1, 0.9, 0.45, 0, 0.5, 1])
        ref = torch.arange(6)
        hz = np.full(6, 225.0)
        self.assertEqual(
            lead.hold_reference(ref, hz, gain).tolist(), [0, 0, 0, 3, 4, 5]
        )
        hz[1] = 0
        torch.testing.assert_close(lead.hold_reference(ref, hz, gain), ref)
