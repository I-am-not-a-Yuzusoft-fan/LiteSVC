"""Role-bound V3.6 content supervision in the V6.5 role unit path."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from litesvc.acoustic import v65_diction as diction
from litesvc.acoustic.v64_phone import condition
from litesvc.acoustic.v6_lyrics import timed_phones


class DictionTests(unittest.TestCase):
    def test_inference_only_uses_content(self):
        net = diction.Diction().eval()
        views = torch.randn(1, 40, 1536)
        role = SimpleNamespace(scale=torch.ones(768), centre=torch.zeros(768))
        with (
            torch.no_grad(),
            patch.object(net.phone, "decode", side_effect=AssertionError),
        ):
            units = net.predict(views, role)
            self.assertEqual(units.shape, (1, 40, 768))
            self.assertTrue(torch.isfinite(units).all())
            role.scale.fill_(2)
            role.centre.add_(1)
            torch.testing.assert_close(net.predict(views, role), 2 * units + 1)

    def test_onset_and_adjacent_vowel_only(self):
        g = condition(timed_phones("0.03 0.30 a\n0.30 0.36 k\n0.36 0.80 i", 90), None)[
            None
        ]
        base = torch.zeros(1, 90, 768)
        units = torch.ones_like(base)
        mixed = diction.blend(base, units, g)
        self.assertGreater(mixed[0, 33, 0], 0)
        self.assertGreater(mixed[0, 37, 0], 0)
        self.assertLessEqual(mixed.max(), 0.90)
        self.assertFalse(mixed[:, 60:].any())
        for i in (31, 37):
            g[:, i, 1] = 0
            self.assertFalse(diction.blend(base, units, g)[:, i].any())
        self.assertTrue(
            torch.equal(diction.blend(base, units, torch.zeros_like(g)), base)
        )
        self.assertTrue(torch.equal(diction.blend(base, units, g, strength=0), base))

    def test_mismatched_role_never_loads_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            bundle = Path(directory)
            torch.save(
                dict(format=diction.FORMAT, checkpoint_sha256="other"),
                bundle / diction.FILE,
            )
            with self.assertRaisesRegex(ValueError, "咬字分支"):
                diction.load(bundle, "current", "cpu")

    def test_validation_uses_clean_view_and_masks_padding(self):
        views = torch.stack([torch.full((40, 3), float(j)) for j in (1, 2, 3)])
        short = torch.ones(40, 2)
        x, _, _, mask, clean, _ = diction.batch([(views, short, short, short)], "cpu")
        self.assertTrue(torch.equal(x, clean))
        self.assertTrue(torch.equal(x[0, :40], views[0]))
        self.assertTrue(torch.equal(mask[0, :40], torch.ones(40, 1)))
        self.assertFalse(mask[:, 40:].any())
