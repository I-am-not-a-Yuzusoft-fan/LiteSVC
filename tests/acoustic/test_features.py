import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf


class Features(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "features"
        self.manifest = self.root / "manifest.json"
        (self.root / "source.json").write_text(
            json.dumps(str(self.root)), encoding="utf8"
        )
        self.items = [dict(source="tone.wav", start=1600, end=17600, split="train")]

    def extract(self, *options):
        self.manifest.write_text(json.dumps({"items": self.items}), encoding="utf8")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "features",
                self.manifest,
                self.output,
                *options,
            ],
            check=True,
        )
        return json.loads((self.output / "report.json").read_text(encoding="utf8"))

    def test_reports_bad_input_and_omits_pending_review(self):
        self.items.append(dict(source="pending.wav", start=0, end=4000, split="review"))
        report = self.extract()
        self.assertEqual(len(report["items"]), 1)
        row = report["items"][0]
        self.assertEqual(row["source"], "tone.wav")
        self.assertIn("audio", row["error"])
        self.assertEqual(report["stats"]["frames"], 0)

    def tone(self, name="tone.wav", amp=0.4):
        y = amp * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000)
        sf.write(
            self.root / name, np.r_[np.ones(1600) * 0.9, y, np.ones(1600) * 0.9], 16000
        )

    def test_mel_grid_excludes_padding_and_uses_selected_interval(self):
        self.tone()
        row = self.extract("--until", "mel")["items"][0]
        self.assertEqual((row["seconds"], row["frames"]), (1, 94))
        with np.load(self.output / row["sample"]) as audio:
            self.assertEqual(audio["mel"].shape, (94, 100))
            self.assertEqual(audio["rms"].shape, (94,))
            np.testing.assert_allclose(audio["rms"], 0.283, atol=0.012)
            self.assertAlmostEqual(audio["time"][-1], 0.992)
            self.assertTrue(np.isfinite(audio["mel"]).all())

    def test_train_only_statistics(self):
        self.tone()
        self.tone("other.wav", 0.1)
        self.items.append(dict(self.items[0], source="other.wav", split="val"))
        stats = self.extract("--until", "mel")["stats"]
        self.assertEqual(stats["frames"], 94)
        self.assertAlmostEqual(stats["rms"]["mean"], 0.283, delta=0.005)
        self.assertEqual(len(stats["mel"]["std"]), 100)

    def test_reuses_unchanged_samples_and_reports_audio_changes(self):
        self.tone()
        self.tone("other.wav", 0.15)
        self.items.append(dict(self.items[0], source="other.wav", split="test"))
        original = self.extract("--until", "mel")["items"]
        path = self.output / original[1]["sample"]
        stamp = path.stat().st_mtime_ns
        self.tone(amp=0.3)
        a, b = self.extract("--until", "mel")["items"]
        self.assertEqual(a["cache"]["mel"], "audio changed")
        self.assertEqual(b["cache"]["mel"], "hit")
        self.assertEqual(path.stat().st_mtime_ns, stamp)

    @unittest.skipUnless(os.getenv("LITESVC_MODELS"), "local RMVPE required")
    def test_pitch_on_mel_grid(self):
        self.tone()
        y, sr = sf.read(self.root / "tone.wav")
        y[9600:] = 0
        sf.write(self.root / "tone.wav", y, sr)
        row = self.extract(
            "--until", "pitch", "--models", os.environ["LITESVC_MODELS"]
        )["items"][0]
        with np.load(self.output / row["sample"]) as data:
            self.assertEqual(data["f0"].shape, (94,))
            self.assertAlmostEqual(np.median(data["f0"][8:38]), 220, delta=5)
            self.assertTrue(data["voiced"][8:38].all())
            self.assertFalse(data["voiced"][60:].any())
            self.assertEqual(data["f0"][-1], 0)

    @unittest.skipUnless(os.getenv("LITESVC_MODELS"), "local models required")
    def test_aligned_content(self):
        self.tone()
        row = self.extract("--models", os.environ["LITESVC_MODELS"])["items"][0]
        with np.load(self.output / row["sample"]) as data:
            self.assertEqual(data["content"].shape, (94, 768))
            self.assertTrue(np.isfinite(data["content"]).all())
            self.assertGreater(data["content"].std(), 0.001)
            self.assertEqual(data["time"][0], 0)
            self.assertLess(data["time"][-1], 1)

    @unittest.skipUnless(os.getenv("LITESVC_MODELS"), "local models required")
    def test_pitch_threshold_only(self):
        self.tone()
        args = ["--models", os.environ["LITESVC_MODELS"]]
        self.extract(*args)
        row = self.extract(*args, "--threshold", "0.99")["items"][0]
        self.assertEqual(
            row["cache"], dict(mel="hit", pitch="config changed", content="hit")
        )
        with np.load(self.output / row["sample"]) as data:
            self.assertFalse(data["voiced"].any())

    @unittest.skipUnless(os.getenv("LITESVC_MODELS"), "local models required")
    def test_voiced_train_stats(self):
        self.tone()
        sf.write(
            self.root / "high.wav",
            0.3 * np.sin(2 * np.pi * 440 * np.arange(18000) / 16000),
            16000,
        )
        self.items.append(dict(self.items[0], source="high.wav", split="test"))
        report = self.extract(
            "--until", "pitch", "--models", os.environ["LITESVC_MODELS"]
        )
        self.assertAlmostEqual(
            report["stats"]["log_f0"]["mean"], np.log(220), delta=0.025
        )
        self.assertGreater(report["stats"]["log_f0"]["count"], 80)

    @unittest.skipUnless(os.getenv("LITESVC_MODELS"), "local models required")
    def test_stage_report(self):
        self.tone()
        report = self.extract("--models", os.environ["LITESVC_MODELS"])
        for name in ("mel", "pitch", "content"):
            stage = report["stages"][name]
            self.assertGreater(stage["seconds"], 0)
            self.assertIn(stage["device"], ["cpu", "cuda"])
            self.assertGreaterEqual(stage["peak_cuda_bytes"], 0)
        cached = self.extract("--models", self.root)
        self.assertEqual(
            cached["items"][0]["cache"], dict(mel="hit", pitch="hit", content="hit")
        )
        self.assertEqual(cached["stages"]["content"]["device"], "cache")

    def test_silent_clip_is_reported_and_excluded_from_stats(self):
        sf.write(self.root / "tone.wav", np.zeros(17600), 16000)
        report = self.extract("--until", "mel")
        self.assertEqual(report["stats"]["frames"], 0)
        self.assertIn("silent", report["items"][0]["error"])

    def test_damaged_cache_is_rebuilt(self):
        self.tone()
        row = self.extract("--until", "mel")["items"][0]
        (self.output / row["sample"]).write_bytes(b"truncated")
        repaired = self.extract("--until", "mel")["items"][0]
        self.assertEqual(repaired["cache"]["mel"], "invalid cache")
        self.assertEqual(repaired["frames"], 94)
