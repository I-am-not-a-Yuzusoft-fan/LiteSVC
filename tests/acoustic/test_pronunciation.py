import unittest

import numpy as np
import torch

from litesvc.acoustic.pronunciation import exemplars, retarget, select_edits, splice


class PronunciationTests(unittest.TestCase):
    def test_pitch_and_source_are_preserved(self):
        units = torch.zeros(30, 4)
        pitch = torch.arange(30)
        bank = exemplars([(0, 26460, units + 1, pitch)], {"ku": 0.3125}, {})
        _, _, changed, contour = next(
            retarget([(0, 26460, units, pitch)], [(0.3125, "ku", 0)], bank)
        )
        self.assertIs(contour, pitch)
        self.assertEqual(units.count_nonzero(), 0)
        self.assertGreater(changed[15].min(), 0.9)
        self.assertEqual(changed[:8].count_nonzero(), 0)

    def test_splice_bounds(self):
        x = np.zeros(1000)
        y = splice(x, x + 1, [(0, "ku", 0), (0.999, "ki", 0)], 1000)
        self.assertEqual(y[0], 1)
        self.assertEqual(y[-1], 1)
        np.testing.assert_array_equal(y[175:825], x[175:825])

    def test_keep_correct_and_skip_missing(self):
        options = {
            "original": [(1, "k"), (1.02, "u")],
            "retry": [(1, "k"), (1.02, "u"), (2, "k"), (2.04, "I"), (3, "g")],
        }
        self.assertEqual(
            select_edits([(1, "ku", 0), (2, "ki", 0), (3, "go", 0)], options),
            {"retry": [(2, "ki", 0)]},
        )
