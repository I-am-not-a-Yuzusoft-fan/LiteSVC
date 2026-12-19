import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from litesvc.acoustic import v6_diction as d


class Diction(unittest.TestCase):
    def test_extra_vowel_routes_whole_syllable(self):
        ref = [(0.1, "t"), (0.13, "o"), (0.3, "r"), (0.34, "i"), (1.4, "m")]
        drift = ref[:4] + [(0.49, "o")] + ref[4:]
        spans = d.plan(ref, [drift, ref], 1.6)
        self.assertEqual(len(spans), 1)
        a, b, k = spans[0]
        self.assertTrue(a < 0.3 < 0.49 < b < 1.4)
        self.assertEqual(k, 1)
        self.assertEqual(d.plan(ref, [ref, ref], 1.6), [])

    def test_silent_reference_passes_through(self):
        x = np.zeros(4410, dtype=np.float32)
        with patch.object(d, "tokens", return_value=[]):
            self.assertIs(d.route(x, x, x, x, None), x)

    def test_join_preserves_length_and_bounds(self):
        x = np.zeros(44100, dtype=np.float32)
        y = x + 0.8
        z = d.render([x, y], [(0.2, 0.7, 1)])
        self.assertEqual(len(x), len(z))
        self.assertAlmostEqual(z[20000], 0.8)
        self.assertEqual(z[0], 0)
        self.assertEqual(z[-1], 0)
        with self.assertRaises(ValueError):
            d.render([x, y[:-1]], [])

    def test_mismatched_roles_fail_before_publish(self):
        with TemporaryDirectory() as t:
            path = Path(t)
            (path / "v6-role.json").write_text(
                json.dumps(dict(format="independent-v1", voice="a"))
            )
            (path / "voice.json").write_text(
                json.dumps(dict(voice="b", model="nsf-v1"))
            )
            with self.assertRaises(ValueError):
                d.attach(path, path, path / "dual")
            self.assertFalse((path / "dual").exists())
