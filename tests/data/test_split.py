import csv
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class Split(unittest.TestCase):
    def test_repeatable_split_and_review(self):
        script = Path("litesvc/data/split.py").resolve()
        with tempfile.TemporaryDirectory() as tmp:
            notes = Path(tmp) / "notes"
            notes.mkdir()
            with (notes / "lan.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["file", "seconds", "active25", "periodic", "nearclip"])
                for n, seconds in [(1, 3), (160, 2), (180, 3), (201, 0.3)]:
                    writer.writerow(
                        [
                            f"aid_{n:06}.ogg",
                            seconds,
                            min(seconds, 2),
                            min(seconds, 1),
                            0,
                        ]
                    )
            for _ in range(2):
                subprocess.run([sys.executable, script], cwd=tmp, check=True)
                with (notes / "lan_split.csv").open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(
                    [r["split"] for r in rows], ["train", "val", "test", "review"]
                )
                self.assertIn("short", rows[-1]["flags"])
