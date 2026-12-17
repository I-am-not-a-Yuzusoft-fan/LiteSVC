import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from litesvc.web import library, server
from litesvc.web.training import partition
from litesvc.web.worker import mix
import numpy as np


class Studio(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        p = self.root / "歌.wav"
        p.touch()
        self.cfg = dict(
            action="cover", source=str(p), version="3.6", model="test", label="03"
        )
        self.models = {"test": dict(labels=["03", "07"])}

    def test_v4_requires_clarity(self):
        self.cfg.update(version="4", label="")
        with self.assertRaises(ValueError):
            library.options(self.cfg, self.models)
        self.models["test"]["articulation"] = True
        with self.assertRaises(ValueError):
            library.options(self.cfg, self.models)
        self.models["test"]["clarity"] = True
        self.assertTrue(library.options(self.cfg, self.models)["clarity"])
        self.assertTrue(library.options(self.cfg, self.models)["articulation"])
        self.cfg.update(version="3.6", clarity=True)
        self.assertNotIn("clarity", library.options(self.cfg, self.models))

    def test_versions(self):
        self.assertEqual(library.options(self.cfg, self.models)["label"], "03")
        self.cfg.update(version="3.5", vocal="0.5")
        cfg = library.options(self.cfg, self.models)
        self.assertEqual(cfg["label"], "")
        self.assertEqual(cfg["vocal"], 0.5)

    def test_public_bundle_without_dictionary(self):
        folder = self.root / "model" / "Demo"
        folder.mkdir(parents=True)
        library.save(folder / "voice.json", dict(voice="Demo", model="nsf-weights-v1"))
        for name in ("best.pt", "diffusion.pt", "small.pt", "rmvpe.onnx"):
            (folder / name).touch()
        with patch.object(library, "ROOT", self.root):
            self.assertNotIn("Demo", library.voices())
            (folder / "vocoder.oudep").touch()
            models = library.voices()
            self.cfg.update(model="Demo", label="", retrieve=1)
            self.assertEqual(library.options(self.cfg, models)["retrieve"], 0)
            self.cfg.update(label="03")
            with self.assertRaises(ValueError):
                library.options(self.cfg, models)

    def test_publish_survives_output_cleanup(self):
        with (
            patch.object(library, "ROOT", self.root),
            tempfile.TemporaryDirectory() as tmp,
        ):
            b = Path(tmp) / "bundle"
            b.mkdir()
            library.save(b / "voice.json", dict(voice="Singer", model="nsf-v1"))
            for f in ("bank.pt", "best.pt", "small.pt", "rmvpe.onnx", "vocoder.oudep"):
                (b / f).touch()
            library.publish(
                "take",
                b,
                Path(self.cfg["source"]),
                Path(self.cfg["source"]),
                ["a", "b"],
            )
            with self.assertRaises(FileExistsError):
                library.publish("take", b, Path(self.cfg["source"]))
        with patch.object(library, "ROOT", self.root):
            v = library.voices()["take"]
            self.assertTrue(v["diff"].exists())
            self.assertEqual(v["labels"], ["a", "b"])

    def test_training_modes(self):
        self.cfg.update(
            action="pipeline",
            role="Test",
            folder=str(self.root),
            kind="speech",
            group="file",
        )
        self.assertEqual(library.options(self.cfg, self.models)["group"], "none")
        self.cfg.update(kind="song")
        self.assertEqual(library.options(self.cfg, self.models)["group"], "file")
        self.cfg.update(version="3.5")
        self.assertEqual(library.options(self.cfg, self.models)["group"], "none")

    def test_invalid_controls(self):
        for changes in (
            dict(label="04"),
            dict(shift=13),
            dict(timbre="nan"),
            dict(model="other"),
            dict(source=""),
        ):
            with self.assertRaises(ValueError):
                library.options({**self.cfg, **changes}, self.models)

    def test_group_holdout(self):
        rows = [dict(label=str(n // 4), digest=str(n), source=str(n)) for n in range(8)]
        labels = partition(rows)
        self.assertEqual(len(labels), 6)
        self.assertTrue(
            all((r["digest"] in labels) == (r["split"] == "train") for r in rows)
        )
        with self.assertRaises(ValueError):
            partition(rows[:-1])

    def test_no_partial_models_or_path_escape(self):
        with (
            patch.object(library, "RUNS", self.root),
            patch.object(library, "ROOT", self.root),
        ):
            p = self.root / "partial"
            (p / "range/bundle").mkdir(parents=True)
            (p / "range/bundle/voice.json").touch()
            self.assertEqual(library.voices(), {})
        with self.assertRaises(ValueError):
            server.job_path("../outside")

    def test_stereo_mix_and_peak(self):
        opts = dict(shift=0, vocal=0, backing=0)
        vocal = np.full(100, 0.1)
        backing = np.zeros((100, 2))
        backing[:, 0] = 0.2
        y = mix(vocal, backing, opts)
        np.testing.assert_allclose(y[0], [0.3, 0.1])
        self.assertLessEqual(abs(mix(vocal * 30, backing, opts)).max(), 0.941)
