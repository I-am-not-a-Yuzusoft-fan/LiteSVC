import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf


class Adaptation(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.report = self.root / "report.json"
        self.oof = self.root / "folds"
        rows = []
        for i in range(6):
            sr = 24000
            hz = 200 + i * 20
            audio = (0.2 * np.sin(2 * np.pi * hz * np.arange(sr) / sr)).astype("f")
            sf.write(self.root / f"{i}.wav", audio, sr, subtype="FLOAT")
            digest = hashlib.sha256(b"24000" + audio.tobytes()).hexdigest()
            name = f"{i}.npz"
            rng = np.random.default_rng(i)
            np.savez(
                self.root / name,
                content=rng.normal(size=(94, 768)).astype("f"),
                mel=rng.normal(-5, 0.5, (94, 100)).astype("f"),
                f0=np.full(94, hz),
                voiced=np.ones(94, bool),
                rms=rng.uniform(0.1, 0.2, 94),
            )
            rows.append(
                dict(
                    source=f"{i}.wav",
                    sample=name,
                    frames=94,
                    split="val" if i == 5 else "train",
                    start=0,
                    end=sr,
                    audio_sha256=digest,
                )
            )
        stats = {
            key: dict(mean=mean, std=1.0)
            for key, mean in (("log_f0", 5.4), ("rms", 0.15), ("mel", -5.0))
        }
        self.report.write_text(json.dumps(dict(items=rows, stats=stats)))

    def cli(self, command, *args):
        subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                command,
                self.report,
                self.oof,
                *args,
                "--device",
                "cpu",
            ],
            check=True,
            env=dict(os.environ, OMP_NUM_THREADS="2"),
        )

    def test_crossfit_predicts_only_unseen_training_clips(self):
        self.cli("crossfit", "--epochs", "1")
        folds = json.loads((self.oof / "folds.json").read_text())["folds"]
        self.assertEqual(len(folds), 5)
        self.assertCountEqual(
            [x for f in folds for x in f["held"]], [f"{i}.npz" for i in range(5)]
        )
        for f in folds:
            self.assertNotIn("5.npz", f["train"])
            self.assertFalse(set(f["train"]) & set(f["held"]))
            with np.load(self.oof / f["held"][0]) as data:
                self.assertEqual(data["mel"].shape, (94, 100))
                self.assertTrue(np.isfinite(data["mel"]).all())

    @unittest.skipUnless(os.getenv("LITESVC_WEIGHTS"), "Local Vocos required")
    def test_adapter_learns_from_crossfit_audio(self):
        self.cli("crossfit", "--epochs", "1")
        out = self.root / "adapt"
        self.cli(
            "adapt",
            out,
            "--weights",
            os.environ["LITESVC_WEIGHTS"],
            "--source",
            self.root,
            "--steps",
            "2",
            "--batch-size",
            "2",
        )
        log = json.loads((out / "adaptation.json").read_text())
        self.assertEqual(log["examples"], 5)
        self.assertGreater(log["curve"][-1]["spectral"], 0)
        self.assertTrue((out / "adapter.pt").is_file())

        run = self.root / "model"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "train",
                self.report,
                run,
                "--epochs",
                "1",
                "--device",
                "cpu",
            ],
            check=True,
        )
        dest = self.root / "listen"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "compare",
                self.report,
                run / "best.pt",
                dest,
                "--source",
                self.root,
                "--weights",
                os.environ["LITESVC_WEIGHTS"],
                "--device",
                "cpu",
                "--adapter",
                out / "adapter.pt",
            ],
            check=True,
        )
        comparison = json.loads((dest / "comparison.json").read_text())
        self.assertEqual(comparison["adapter"], "adapter.pt")
        self.assertEqual([row["source"] for row in comparison["items"]], ["5.wav"])
        x, sr = sf.read(dest / comparison["items"][0]["predicted"])
        self.assertEqual(sr, 24000)
        self.assertTrue(np.isfinite(x).all())
        self.assertGreater(x.std(), 1e-5)

        tuned = self.root / "tuned"
        self.cli(
            "adapt",
            tuned,
            "--tune-vocos",
            "--periodicity",
            "--weights",
            os.environ["LITESVC_WEIGHTS"],
            "--source",
            self.root,
            "--steps",
            "2",
            "--batch-size",
            "2",
        )
        log = json.loads((tuned / "vocos.json").read_text())
        self.assertLess(log["trainable"], log["total"])
        self.assertGreater(log["trainable"], 0)
        other = self.root / "second"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "compare",
                self.report,
                run / "best.pt",
                other,
                "--source",
                self.root,
                "--weights",
                os.environ["LITESVC_WEIGHTS"],
                "--device",
                "cpu",
                "--adapter",
                out / "adapter.pt",
                "--vocos-tuning",
                tuned / "vocos.pt",
            ],
            check=True,
        )
        y, _ = sf.read(other / comparison["items"][0]["predicted"])
        self.assertTrue(np.isfinite(y).all())
        self.assertGreater(y.std(), 1e-5)
        self.assertFalse(np.array_equal(x, y))

        import torch

        for row in json.loads(self.report.read_text())["items"]:
            torch.save(
                dict(digest=row["audio_sha256"], layers=torch.zeros(50, 3, 768)),
                self.root / (row["sample"] + ".pt"),
            )
        for mode in ("flow", "joint", "gan", "transient"):
            extra = ["--intermediate", self.root] if mode == "transient" else []
            with self.subTest(mode=mode):
                refiner = self.root / mode
                self.cli(
                    "refine",
                    refiner,
                    "--mode",
                    mode,
                    *extra,
                    "--adapter",
                    out / "adapter.pt",
                    "--weights",
                    os.environ["LITESVC_WEIGHTS"],
                    "--source",
                    self.root,
                    "--steps",
                    "2",
                    "--batch-size",
                    "2",
                )
                self.assertEqual(
                    json.loads((refiner / "training.json").read_text())["samples"], 5
                )
                dest = self.root / (mode + "-audio")
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "litesvc",
                        "compare",
                        self.report,
                        run / "best.pt",
                        dest,
                        "--source",
                        self.root,
                        "--weights",
                        os.environ["LITESVC_WEIGHTS"],
                        "--device",
                        "cpu",
                        "--refiner",
                        refiner,
                        *extra,
                        *(["--excitation"] if mode == "transient" else []),
                    ],
                    check=True,
                )
                logged = json.loads((dest / "comparison.json").read_text())
                self.assertEqual(logged["refiner"], mode)
                self.assertEqual(logged["excitation"], mode == "transient")
                signal, sr = sf.read(dest / logged["items"][0]["predicted"])
                self.assertTrue(np.isfinite(signal).all())
                self.assertAlmostEqual(len(signal) / sr, 1, delta=0.012)
                self.assertGreater(signal.std(), 1e-5)
