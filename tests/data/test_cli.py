import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf


class Dialogue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.src = self.root / "source"
        self.src.mkdir()
        self.out = self.root / "result"
        tone = 0.3 * np.sin(2 * np.pi * 200 * np.arange(32000) / 16000)
        for name, audio in {
            "a": tone,
            "b": tone,
            "silent": tone * 0,
            "long": np.r_[np.tile(tone, 3), np.zeros(8000), np.tile(tone, 3)],
        }.items():
            sf.write(self.src / (name + ".wav"), audio, 16000)
        (self.src / "broken.wav").write_bytes(b"broken")

    def cli(self, *args):
        subprocess.run([sys.executable, "-m", "litesvc", *args], check=True)

    def test_audit(self):
        self.cli("audit", self.src, self.out)
        report = json.loads((self.out / "audit.json").read_text(encoding="utf8"))
        a = report["a.wav"]
        self.assertEqual((a["channels"], a["seconds"]), (1, 2))
        self.assertAlmostEqual(a["hz"], 200, delta=4)
        self.assertAlmostEqual(a["rms"], 0.212, places=2)
        self.assertEqual(report["b.wav"]["sha256"], a["sha256"])
        for file, flag in zip(
            ["b", "silent", "long", "broken"], ["duplicate", "silent", "long", "decode"]
        ):
            self.assertIn(flag, report[file + ".wav"]["flags"])

    def test_review(self):
        self.cli("audit", self.src, self.out)
        previous = None
        for _ in range(2):
            self.cli("review", self.out, "--slice", "long.wav", "--exclude", "b.wav")
            data = json.loads((self.out / "manifest.json").read_text(encoding="utf8"))
            self.assertEqual(data["excluded"], ["b.wav"])
            self.assertTrue((self.out / "listen/long/long.wav").exists())
            clips = [r for r in data["items"] if r["source"] == "long.wav"]
            self.assertEqual(len(clips), 2)
            self.assertEqual(clips[0]["end"], clips[1]["start"])
            self.assertEqual(clips[0]["split"], clips[1]["split"])
            self.assertAlmostEqual(sum(data["active_seconds"].values()), 14, delta=0.05)
            if _:
                self.assertEqual(previous, data)
            previous = data

    def test_chapter(self):
        for i in range(20):
            chapter = self.src / str(i)
            chapter.mkdir()
            for j in range(2):
                sf.write(
                    chapter / f"{j}.wav",
                    0.3
                    * np.sin(2 * np.pi * (220 + i * 2 + j) * np.arange(32000) / 16000),
                    16000,
                )
        self.cli("audit", self.src, self.out)
        self.cli("review", self.out, "--keep", "b.wav")
        data = json.loads((self.out / "manifest.json").read_text(encoding="utf8"))
        labels = {r["source"]: r["split"] for r in data["items"]}
        self.assertEqual(labels["a.wav"], labels["b.wav"])
        for i in range(20):
            self.assertEqual(labels[f"{i}/0.wav"], labels[f"{i}/1.wav"])

    def test_changed_source_requires_new_audit(self):
        self.cli("audit", self.src, self.out)
        sf.write(self.src / "a.wav", np.zeros(32000), 16000)
        result = subprocess.run(
            [sys.executable, "-m", "litesvc", "review", self.out], capture_output=True
        )
        self.assertIn(b"repeat audit", result.stderr)

    def test_short_includes_brief_activity_but_not_silence(self):
        tone, sr = sf.read(self.src / "a.wav")
        sf.write(self.src / "brief.wav", np.r_[tone[:6400], np.zeros(sr)], sr)
        sf.write(self.src / "tiny.wav", tone[:12000], sr)
        sf.write(self.src / "zero.wav", np.zeros(4000), sr)
        self.cli("audit", self.src, self.out)
        report = json.loads((self.out / "audit.json").read_text(encoding="utf8"))
        for name in ("brief.wav", "tiny.wav"):
            self.assertEqual(report[name]["flags"], ["short"])
        self.assertIn("silent", report["zero.wav"]["flags"])
        self.assertNotIn("short", report["zero.wav"]["flags"])
        self.cli("review", self.out)
        self.assertTrue((self.out / "listen/short/brief.wav").exists())
        self.assertFalse((self.out / "listen/quiet").exists())
