import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf


class Reconstruction(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "tone.wav"
        sf.write(
            self.source, 0.2 * np.sin(2 * np.pi * 220 * np.arange(16000) / 16000), 16000
        )
        self.output = self.root / "out.wav"

    def run_cli(self, weights):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "reconstruct",
                self.source,
                self.output,
                "--weights",
                weights,
            ],
            capture_output=True,
            text=True,
        )

    def test_missing_weights(self):
        result = self.run_cli(self.root / "missing.bin")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("charactr/vocos-mel-24khz", result.stderr)

    def test_invalid_audio_and_incompatible_weights(self):
        weights = self.root / "wrong.bin"
        weights.write_bytes(b"bad")
        self.assertIn("incompatible", self.run_cli(weights).stderr)
        self.source.write_bytes(b"invalid")
        self.assertIn("audio", self.run_cli(weights).stderr)

    @unittest.skipUnless(os.getenv("LITESVC_WEIGHTS"), "Local Vocos model required")
    def test_real_mel(self):
        result = self.run_cli(os.environ["LITESVC_WEIGHTS"])
        self.assertEqual(result.returncode, 0, result.stderr)
        audio, sr = sf.read(self.output)
        self.assertEqual(sr, 24000)
        self.assertAlmostEqual(len(audio) / sr, 1, delta=0.012)
        self.assertGreater(np.std(audio), 0.001)
        log = json.loads(self.output.with_suffix(".json").read_text())
        self.assertEqual(log["n_mels"], 100)
        self.assertGreater(log["elapsed_seconds"], 0)
