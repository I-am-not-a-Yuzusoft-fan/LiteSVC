from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from litesvc.web import stems


class TrackCache(TestCase):
    def test_reuse_and_invalid_cache(self):
        x = np.ones((4096, 2), dtype="float32")
        with (
            TemporaryDirectory() as tmp,
            patch.object(stems, "TRACK_CACHE", Path(tmp)),
            patch.object(
                stems, "isolate", side_effect=lambda a, device: a * 0.5
            ) as split,
        ):
            stems.cached_isolate(x, "cpu")
            np.testing.assert_array_equal(
                stems.cached_isolate(x.copy(), "cpu"), x * 0.5
            )
            split.assert_called_once()
            next(Path(tmp).glob("*.wav")).write_bytes(b"bad")
            np.testing.assert_array_equal(stems.cached_isolate(x, "cpu"), x * 0.5)
            stems.cached_isolate(x * 2, "cpu")
            self.assertEqual(split.call_count, 3)
            self.assertEqual(len(list(Path(tmp).glob("*.wav"))), 2)
