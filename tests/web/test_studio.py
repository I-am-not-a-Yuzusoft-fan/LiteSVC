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

    def test_v6_only_with_trained_character(self):
        self.cfg.update(version="6")
        with self.assertRaises(ValueError):
            library.options(self.cfg, self.models)
        self.models["test"]["v6"] = True
        cfg = library.options(self.cfg, self.models)
        self.assertEqual(cfg["label"], "")
        self.assertNotIn("directEdges", cfg)
        self.cfg.update(action="pipeline")
        with self.assertRaises(ValueError):
            library.options(self.cfg, self.models)

    def test_removed_versions_rejected(self):
        for old in ("3.5", "4", "4.1", "5", "5.1"):
            with self.subTest(version=old), self.assertRaises(ValueError):
                library.options(dict(self.cfg, version=old), self.models)

    def test_v6_training(self):
        self.cfg.update(
            version="6",
            action="pipeline",
            folder=str(self.root),
            role="new",
            kind="dry",
            joint="123",
            fusion_lr="0.0004",
        )
        models = {"rin": {"trainable": True}}
        cfg = library.options(self.cfg, models)
        self.assertEqual(cfg["v6_settings"]["joint"], 123)
        self.assertEqual(cfg["v6_settings"]["fusion_lr"], 0.0004)
        self.assertEqual(cfg["v6_settings"]["warm"], 400)
        for key, value in [("interval", 0), ("batch_size", 1.5), ("role_lr", "nan")]:
            with self.assertRaises(ValueError):
                library.options({**self.cfg, key: value}, models)

    def test_v6_role_is_separate_from_base(self):
        base = self.root / "model/rin"
        role = self.root / "model/new"
        role.mkdir(parents=True)
        base.mkdir()
        library.save(base / "voice.json", dict(model="nsf-v1", voice="Rin"))
        for name in (
            "best.pt",
            "bank.pt",
            "diffusion.pt",
            "rmvpe.onnx",
            "small.pt",
            "vocoder.oudep",
            "consonants.ts",
        ):
            (base / name).touch()
        (self.root / "tools/checkpoints").mkdir(parents=True)
        (self.root / "tools/checkpoints/vec-768-layer-12.onnx").touch()
        library.save(role / "v6-role.json", dict(voice="New"))
        with patch.object(library, "ROOT", self.root):
            self.assertNotIn("new", library.voices())
            (role / "v6.pt").touch()
            models = library.voices()
        self.assertEqual(models["new"]["checkpoint"], role / "v6.pt")
        self.assertEqual(models["new"]["bundle"], base)
        self.cfg.update(model="new", label="")
        with self.assertRaises(ValueError):
            library.options(self.cfg, models)
        self.cfg.update(version="6")
        self.assertEqual(library.options(self.cfg, models)["model"], "new")

    def test_v6_lyrics_and_training_options(self):
        self.cfg.update(version="6")
        self.models["test"]["v5"] = True
        with self.assertRaises(ValueError):
            library.options(self.cfg, self.models)
        self.models["test"]["v6"] = True
        lyrics = self.root / "song.lrc"
        lyrics.write_text("[00:01.00]いま", encoding="utf8")
        self.cfg.update(lyrics=str(lyrics))
        with patch.object(library, "ROOT", self.root):
            with self.assertRaises(ValueError):
                library.options(self.cfg, self.models)
            ctc = self.root / "tools/checkpoints/ja/model_q4.onnx"
            ctc.parent.mkdir(parents=True)
            ctc.touch()
            cfg = library.options(self.cfg, self.models)
            self.assertEqual(cfg["lyrics"], str(lyrics.resolve()))
        self.cfg.update(
            action="train",
            folder=str(self.root),
            role="new",
            kind="dry",
            sidecars=True,
            auto_lyrics=True,
            adv_weight="0.012",
        )
        cfg = library.options(self.cfg, {"rin": {"trainable": True}})
        self.assertTrue(cfg["sidecars"])
        self.assertTrue(cfg["auto_lyrics"])
        self.assertTrue(cfg["clean_lrc"])
        self.assertTrue(cfg["sync_lyrics"])
        for opt in ({"sidecars": False}, {"clean_lrc": False}):
            self.assertFalse(
                library.options({**self.cfg, **opt}, {"rin": {"trainable": True}})[
                    "clean_lrc"
                ]
            )
        self.assertEqual(cfg["v6_settings"]["adv_weight"], 0.012)
        self.assertNotIn("lyrics", cfg)
        with self.assertRaises(ValueError):
            library.options(
                {**self.cfg, "ctc_weight": "-1"}, {"rin": {"trainable": True}}
            )

    def test_cover_and_training_lyrics_are_independent(self):
        self.models["test"]["v6"] = True
        ctc = self.root / "tools/checkpoints/ja/model_q4.onnx"
        ctc.parent.mkdir(parents=True)
        ctc.touch()
        lrc = Path(self.cfg["source"]).with_suffix(".lrc")
        lrc.touch()
        opts = dict(self.cfg, version="6", cover_sidecar=True, cover_auto=True)
        with patch.object(library, "ROOT", self.root):
            cfg = library.options(opts, self.models)
            self.assertEqual(Path(cfg["lyrics"]), lrc)
            self.assertTrue(cfg["cover_sync"] and cfg["cover_sidecar"])
            self.assertNotIn("cover_auto", cfg)
            cfg = library.options(dict(opts, cover_align=False), self.models)
            self.assertNotIn("lyrics", cfg)
            self.assertNotIn("cover_auto", cfg)
            lab = lrc.with_suffix(".lab")
            lab.touch()
            with self.assertRaises(ValueError):
                library.options(opts, self.models)
            cfg = library.options(dict(opts, lyrics=str(lab)), self.models)
            self.assertFalse(cfg["cover_sync"])
            self.assertNotIn("cover_sidecar", cfg)
            cfg = library.options(
                dict(
                    opts,
                    action="pipeline",
                    lyrics=str(lrc),
                    sidecars=True,
                    sync_lyrics=False,
                    kind="song",
                    role="a",
                    folder=str(self.root),
                ),
                {"rin": {"trainable": True}},
            )
            self.assertTrue(cfg["cover_sync"])
            self.assertFalse(cfg["sync_lyrics"])
            cfg = library.options(
                dict(opts, action="preview", cover_sidecar=False), self.models
            )
            self.assertTrue(cfg["cover_auto"])

    def test_lyric_summary(self):
        for name in ["cleaned", "cover-lyrics"]:
            folder = self.root / name
            folder.mkdir()
            library.save(
                folder / "result.json",
                dict(
                    lines=[
                        dict(status="review", timing="verified"),
                        dict(status="skipped"),
                    ]
                ),
            )
        items = server.lyric_summary(self.root)
        self.assertEqual(len(items), 2)
        self.assertTrue(all("1/2" in i and "跳过 1" in i for i in items))

    def test_versions(self):
        self.assertEqual(library.options(self.cfg, self.models)["label"], "03")
        self.cfg.update(label="", vocal="0.5")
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
        self.cfg.update(group="none")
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
