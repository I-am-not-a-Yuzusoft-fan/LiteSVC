import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf


class Training(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "run"
        self.report = self.root / "report.json"
        stats = {
            k: dict(mean=m, std=1) for k, m in dict(mel=-5, rms=0.2, log_f0=5.4).items()
        }
        items = []
        rng = np.random.default_rng(42)
        for i, n in enumerate([94, 60, 94]):
            name = f"{i}.npz"
            np.savez(
                self.root / name,
                content=rng.normal(size=(n, 768)).astype("f"),
                mel=rng.normal(-5, 0.5, (n, 100)).astype("f"),
                f0=np.full(n, 220.0),
                voiced=np.ones(n, bool),
                rms=np.full(n, 0.2),
            )
            items.append(
                dict(
                    source=f"{i}.wav",
                    sample=name,
                    frames=n,
                    split="val" if i == 2 else "train",
                    start=0,
                    end=24000,
                )
            )
        self.report.write_text(json.dumps(dict(stats=stats, items=items)))

    def train(self, *options):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "train",
                self.report,
                self.out,
                "--epochs",
                "3",
                "--device",
                "cpu",
                "--seed",
                "37",
                *options,
            ],
            check=True,
        )
        return json.loads((self.out / "training.json").read_text())

    def test_selects_lowest_validation_loss(self):
        run = self.train()
        self.assertEqual(run["seed"], 37)
        self.assertEqual(len(run["curve"]), 3)
        self.assertGreater(run["parameters"], 1000000)
        self.assertGreater(run["seconds"], 0)
        self.assertEqual(run["peak_cuda_bytes"], 0)
        self.assertTrue((self.out / "best.pt").is_file())
        for point in run["curve"]:
            self.assertEqual(point["train_frames"], 154)
            self.assertTrue(np.isfinite(point["val_l1"]))
        self.assertEqual(
            run["best_epoch"], min(run["curve"], key=lambda p: p["val_l1"])["epoch"]
        )

    def test_xl_trains_on_partial_batch_without_dropping_frames(self):
        run = self.train("--harmonic", "--xl", "--batch-size", "12")
        self.assertEqual(run["config"]["batch_size"], 12)
        self.assertGreater(run["parameters"], 12_000_000)
        self.assertEqual(run["peak_reserved_bytes"], 0)
        for point in run["curve"]:
            self.assertEqual((point["train_frames"], point["val_frames"]), (154, 94))
            self.assertTrue(np.isfinite(point["val_l1"]))

    @unittest.skipUnless(os.getenv("LITESVC_WEIGHTS"), "local Vocos required")
    def test_compare_reloads_best_for_validation_only(self):
        run = self.train("--harmonic", "--xl", "--batch-size", "12")
        self.assertEqual(run["config"]["harmonic"], 0.6)
        self.assertGreater(run["parameters"], 12_000_000)
        sf.write(
            self.root / "2.wav",
            0.2 * np.sin(2 * np.pi * 220 * np.arange(24000) / 24000),
            24000,
        )
        previous = self.root / "previous.pt"
        (self.out / "best.pt").rename(previous)
        self.train("--wide", "--harmonic")
        dest = self.root / "compare"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "compare",
                "--detail",
                "--ensemble",
                self.out / "best.pt",
                self.report,
                self.out / "best.pt",
                dest,
                "--source",
                self.root,
                "--weights",
                os.environ["LITESVC_WEIGHTS"],
                "--device",
                "cpu",
            ],
            check=True,
        )
        result = json.loads((dest / "comparison.json").read_text())
        self.assertTrue(result["detail"])
        self.assertEqual(result["model_count"], 2)
        self.assertEqual(result["epoch"], run["best_epoch"])
        self.assertEqual([r["source"] for r in result["items"]], ["2.wav"])
        self.assertGreater(result["seconds"], 0)
        for key in ("original", "real", "predicted"):
            audio, sr = sf.read(dest / result["items"][0][key])
            self.assertEqual(sr, 24000)
            self.assertAlmostEqual(len(audio) / sr, 1, delta=0.012)
            self.assertTrue(np.isfinite(audio).all())
            self.assertGreater(np.std(audio), 1e-5)
            if key == "predicted":
                self.assertLessEqual(abs(audio).max(), 1.0)

    def test_rejects_validation_leakage(self):
        report = json.loads(self.report.read_text())
        report["items"][2]["source"] = "0.wav"
        report["items"][2]["sample"] = "0.npz"
        self.report.write_text(json.dumps(report))
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "train",
                self.report,
                self.out,
                "--epochs",
                "1",
                "--device",
                "cpu",
            ],
            capture_output=True,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"overlap", result.stderr)

    def test_compare_rejects_changed_original(self):
        self.train()
        report = json.loads(self.report.read_text())
        report["items"][2]["audio_sha256"] = "0" * 64
        self.report.write_text(json.dumps(report))
        sf.write(self.root / "2.wav", np.zeros(24000), 24000)
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "compare",
                self.report,
                self.out / "best.pt",
                self.root / "dest",
                "--source",
                self.root,
                "--weights",
                self.root / "missing.bin",
                "--device",
                "cpu",
            ],
            capture_output=True,
        )
        self.assertIn(b"source changed", result.stderr)
