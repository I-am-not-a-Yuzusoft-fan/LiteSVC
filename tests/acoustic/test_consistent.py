import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf


class SingleVoice(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.output = self.root / "output"

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "litesvc", *args],
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
        )

    def test_consistent_training_rejects_held_out_audio_in_dictionary(self):
        report = self.root / "report.json"
        rows = [
            dict(source=f"{split}.wav", split=split, audio_sha256="a" * 64)
            for split in ("train", "val")
        ]
        report.write_text(json.dumps(dict(items=rows)))
        result = self.cli(
            "train-nsf",
            report,
            self.output,
            "--consistent",
            "--voice",
            "demo",
            "--source",
            self.root,
            "--models",
            self.root,
            "--reference",
            self.root / "val.wav",
            "--vocoder",
            self.root / "vocoder.oudep",
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Training and validation overlap", result.stderr)
        self.assertFalse(self.output.exists())

    def test_range_training_cannot_start_from_another_role(self):
        bundle = self.root / "bundle"
        bundle.mkdir()
        (bundle / "voice.json").write_text(
            json.dumps({"model": "nsf-v1", "voice": "first"})
        )
        result = self.cli("train-range", self.root, self.output, "--voice", "second")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("voice mismatch", result.stderr)
        self.assertFalse(self.output.exists())

    def test_range_requires_stable_high_and_low_after_feedback(self):
        from litesvc.acoustic.curriculum import improved

        before = dict(real=1, low=[1, 1, 1], high=[1, 1, 1])
        quality = {k: dict(frames=500, accepted=475) for k in ("low", "high")}
        after = dict(real=1, low=[1, 0.9, 0.9], high=[1, 0.9, 0.9], feedback=quality)
        self.assertTrue(improved(before, after))
        self.assertFalse(improved(before, dict(after, real=1.05)))
        for direction in quality:
            for noisy in ([1, 1, 0.9], [1, 0.9, 1], [1.08, 0.9, 0.9]):
                self.assertFalse(improved(before, {**after, direction: noisy}))
            for frames in [
                dict(frames=500, accepted=474),
                dict(frames=0, accepted=0),
                dict(frames=1, accepted=1),
            ]:
                failed = {**quality, direction: frames}
                self.assertFalse(improved(before, dict(after, feedback=failed)))

    def test_clock_samples_only_reliable_frames_and_preserves_full_gate(self):
        import torch
        from litesvc.acoustic.curriculum import clock_sample

        mask = torch.arange(128).repeat(32, 1) % 3 != 0
        original = mask.clone()
        subset = clock_sample([None] * 4 + [mask], 13)[4]
        self.assertTrue(torch.equal(mask, original))
        self.assertFalse((subset & ~mask).any())
        self.assertTrue((subset.sum(1) == 42).all())
        self.assertFalse(torch.equal(subset, clock_sample([None] * 4 + [mask], 14)[4]))

    def test_diction_skips_low_confidence_and_silent_words(self):
        from litesvc.acoustic.diction import align

        words = [
            dict(word="ka", start=i, end=i + 0.3, probability=p)
            for i, p in enumerate([0.9, 0.3, 0.9])
        ]
        t = np.arange(0, 3, 0.01)
        tokens, kept = align(words, t, t < 1.9)
        self.assertEqual(len(kept), 1)
        self.assertGreater(tokens[:30].sum(), 0)
        self.assertEqual(tokens[100:].sum(), 0)

    def test_replay_visits_both_directions_of_every_accepted_stage(self):
        from litesvc.acoustic.curriculum import feedback_batch

        current = [np.arange(16), np.arange(16)]
        bank = [[np.arange(16), np.arange(16) + k * 16] for k in range(5)]
        batches = [feedback_batch(current, bank, i) for i in range(40)]
        self.assertTrue(all(x[-1] is None for x in batches[::2]))
        replayed = np.concatenate([x[-1] for x in batches[1::2]])
        np.testing.assert_array_equal(np.sort(replayed), np.arange(80))
        self.assertIsNone(feedback_batch(current, [], 0)[-1])
        np.testing.assert_array_equal(
            feedback_batch(current, None, 3)[-1], np.arange(12, 16)
        )

    def test_rejects_profile_from_another_voice_before_inference(self):
        src = self.root / "source.wav"
        sf.write(src, np.sin(np.arange(24000) * 0.1), 24000)
        hashes = {
            "best.pt": "a" * 64,
            "bank.pt": "b" * 64,
            "listen/01-original.wav": "c" * 64,
        }
        (self.root / "voice.json").write_text(
            json.dumps(dict(model="nsf-v1", voice="demo", sha256=hashes))
        )
        profile = self.root / "tone.json"
        profile.write_text(json.dumps(dict(voice="other", sha256=hashes)))
        result = self.cli(
            "convert",
            src,
            self.output,
            "--bundle",
            self.root,
            "--target-only",
            "--timbre-profile",
            profile,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("profile does not match", result.stderr)
        self.assertFalse(self.output.exists())

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local NSF components")
    def test_profile_preserves_pitch_pause_and_length(self):
        models = Path(os.environ["LITESVC_NSF"])
        src = self.root / "high.wav"
        time = np.arange(48007) / 24000
        wave = 0.24 * np.sin(2 * np.pi * 440 * time)
        wave[(time > 0.7) & (time < 1.3)] = 0
        sf.write(src, wave, 24000)
        config = json.loads((models / "voice.json").read_text())
        profile = self.root / "tone.json"
        profile.write_text(
            json.dumps(
                dict(
                    voice=config["voice"],
                    sha256=config["sha256"],
                    register_mix=0.5,
                    neutral_formants=True,
                    dynamics=0.5,
                    hz=[0, 2000, 8000],
                    gain=[0, 0.2, 0],
                )
            )
        )
        result = self.cli(
            "convert",
            src,
            self.output,
            "--bundle",
            models,
            "--repair-octaves",
            "--target-only",
            "--timbre-profile",
            profile,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / "conversion.json").read_text())
        self.assertEqual(report["timbre"]["register_mix"], 0.5)
        self.assertTrue(report["timbre"]["neutral_formants"])
        self.assertEqual(report["timbre"]["dynamics"], 0.5)
        self.assertFalse(report["excitation"])
        self.assertEqual(report["retrieval"], 1.0)
        y, rate = sf.read(self.output / "converted.wav")
        self.assertEqual((rate, len(y)), (44100, 88213))
        note = y[4410:26460]
        self.assertLess(y[39690:48510].std(), 0.04 * note.std())
        power = abs(np.fft.rfft(note * np.hanning(len(note))))
        self.assertAlmostEqual((power[170:270].argmax() + 170) * 2, 440, delta=5)

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local NSF components")
    def test_consistent_training_packages_only_training_frames(self):
        models = Path(os.environ["LITESVC_NSF"])
        items = []
        for split, hz in (("train", 245), ("val", 330)):
            t = np.arange(24000) / 24000
            name = f"{split}.wav"
            wave = np.where(
                t < 0.7,
                np.sin(2 * np.pi * hz * t),
                np.random.default_rng(12).normal(0, 0.2, len(t)),
            )
            sf.write(self.root / name, 0.25 * wave, 24000)
            items.append(dict(split=split, source=name, start=0, end=len(t)))
        manifest = self.root / "manifest.json"
        manifest.write_text(json.dumps(dict(items=items)))
        (self.root / "source.json").write_text(json.dumps(str(self.root)))
        features = self.root / "features"
        result = self.cli(
            "features", manifest, features, "--models", models, "--until", "pitch"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        result = self.cli(
            "train-nsf",
            features / "report.json",
            self.output,
            "--consistent",
            "--voice",
            "demo",
            "--steps",
            "1",
            "--device",
            "cpu",
            "--source",
            self.root,
            "--models",
            models,
            "--reference",
            self.root / "val.wav",
            "--vocoder",
            models / "vocoder.oudep",
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.output / "training.json").read_text())
        self.assertTrue(report["consistent"])
        self.assertTrue(20 < report["dictionary_frames"] <= 44)
        profile = json.loads((self.output / "bundle" / "voice.json").read_text())
        self.assertEqual(profile["voice"], "demo")
        self.assertIn("bank.pt", profile["sha256"])
