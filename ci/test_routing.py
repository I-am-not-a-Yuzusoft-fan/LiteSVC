import unittest
from check import GROUPS, select


class Routing(unittest.TestCase):
    def test_scope(self):
        self.assertEqual(
            sorted(n for ids in GROUPS.values() for n in ids), list(range(2, 15))
        )
        self.assertEqual(select(["docs/results.md"]), ["docs"])
        self.assertEqual(select(["litesvc/web/page.py"]), ["web"])
        self.assertEqual(select(["requirements/audio.txt"]), ["audio", "web"])
        self.assertEqual(
            select(["tests/data/test_split.py"]),
            ["acoustic", "audio", "data", "evaluation", "web"],
        )
        self.assertEqual(select(["litesvc/common.py"]), list(GROUPS))
        self.assertEqual(select(["tests/web/test_ui.py", "ci/check.py"]), list(GROUPS))
