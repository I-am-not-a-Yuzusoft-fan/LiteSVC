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

    @patch.object(library, "humming_ready", lambda: True)
    @patch.object(library, "v6_ready", lambda: True)
    def test_humming_preserves_full_vocal(self):
        self.models["test"]["v6"] = True
        data = dict(self.cfg, version="6", humming=True)
        self.assertTrue(library.options(data, self.models)["humming"])
        with self.assertRaisesRegex(ValueError, "Karaoke"):
            library.options(dict(data, solo=True), self.models)
        self.assertNotIn(
            "humming", library.options(dict(self.cfg, humming=True), self.models)
        )

    @patch.object(library, "lead_ready", lambda: True)
    @patch.object(library, "humming_ready", lambda: True)
    def test_v62_uses_full_vocals_and_only_independent_models(self):
        self.models["test"].update(
            v6=True, independent=True, settings={"content": "role-contentvec-v1"}
        )
        data = dict(self.cfg, version="6.2", vocal_only=True)
        cfg = library.options(data, self.models)
        self.assertTrue(cfg["humming"])
        self.assertFalse(cfg["solo"])
        with self.assertRaisesRegex(ValueError, "Karaoke"):
            library.options(dict(data, solo=True), self.models)
        self.models["test"]["independent"] = False
        with self.assertRaisesRegex(ValueError, "ContentVec"):
            library.options(data, self.models)

    @patch.object(library, "lead_ready", lambda: True)
    @patch.object(library, "humming_ready", lambda: True)
    @patch.object(library, "activity_ready", lambda: True)
    @patch.object(library, "v6_ready", lambda: True)
    def test_v64_separates_inference_from_same_role_upgrades(self):
        from litesvc.acoustic.v64_phone import FORMAT

        model = self.models["test"]
        model.update(
            v6=True,
            independent=True,
            checkpoint="v6.pt",
            role="singer",
            settings={"content": "role-contentvec-v1"},
        )
        cover = dict(self.cfg, version="6.4", phrase=False)
        with self.assertRaisesRegex(ValueError, "V6.4"):
            library.options(cover, self.models)
        train = dict(
            cover,
            action="train",
            role="singer",
            kind="speech",
            folder=str(self.root),
            init_model="test",
        )
        self.assertEqual(library.options(train, self.models)["init_model"], "test")
        with self.assertRaisesRegex(ValueError, "同名"):
            library.options(dict(train, role="other"), self.models)
        model["settings"]["articulation"] = FORMAT
        self.assertTrue(library.options(cover, self.models)["phrase"])
        for version in ("6", "6.2", "6.3", "3.6"):
            with self.assertRaises(ValueError):
                library.options(dict(cover, version=version), self.models)

    @patch.object(library, "lead_ready", lambda: True)
    @patch.object(library, "humming_ready", lambda: True)
    @patch.object(library, "activity_ready", lambda: True)
    @patch.object(library, "v6_ready", lambda: True)
    def test_v65_matches_generator_version_and_blocks_other_roles(self):
        from litesvc.acoustic.v64_phone import FORMAT
        from litesvc.acoustic.v65_generator import FORMAT as generator

        model = self.models["test"]
        model.update(
            v6=True,
            independent=True,
            checkpoint="v6.pt",
            role="singer",
            settings={"content": "role-contentvec-v1", "articulation": FORMAT},
        )
        cover = dict(self.cfg, version="6.5", phrase=False)
        with self.assertRaisesRegex(ValueError, "V6.5"):
            library.options(cover, self.models)
        train = dict(
            cover,
            action="train",
            role="singer",
            kind="dry",
            folder=str(self.root),
            init_model="test",
        )
        self.assertEqual(library.options(train, self.models)["init_model"], "test")
        with self.assertRaisesRegex(ValueError, "同名"):
            library.options(dict(train, role="other"), self.models)
        model["settings"]["generator"] = generator
        with self.assertRaisesRegex(ValueError, "咬字分支"):
            library.options(dict(cover, diction36=True), self.models)
        model["diction36"] = True
        self.assertTrue(
            library.options(dict(cover, diction36=True), self.models)["diction36"]
        )
        with self.assertRaisesRegex(ValueError, "V6.5"):
            library.options(dict(cover, version="6.4", diction36=True), self.models)
        self.assertTrue(library.options(cover, self.models)["phrase"])
        self.assertFalse(library.compatible64(model))
        for version in ("6.4", "6.3", "6.2", "6", "3.6"):
            with self.assertRaises(ValueError):
                library.options(dict(cover, version=version), self.models)
        with self.assertRaisesRegex(ValueError, "同名"):
            library.options(dict(train, version="6.4"), self.models)

    @patch.object(library, "lead_ready", lambda: True)
    @patch.object(library, "humming_ready", lambda: True)
    def test_v63_keeps_existing_role_and_optional_side_channel(self):
        from litesvc.web import worker

        self.models["test"].update(
            v6=True, independent=True, settings={"content": "role-contentvec-v1"}
        )
        data = dict(self.cfg, version="6.3", vocal_only=True)
        with patch.object(library, "activity_ready", return_value=False):
            with self.assertRaisesRegex(ValueError, "train-lead-v63"):
                library.options(data, self.models)
            with patch.object(library, "v6_ready", return_value=True):
                train = dict(
                    data,
                    action="train",
                    role="new",
                    folder=str(self.root),
                    kind="speech",
                )
                self.assertEqual(library.options(train, {})["role"], "new")
                with self.assertRaisesRegex(ValueError, "train-lead-v63"):
                    library.options(dict(train, action="pipeline"), {})
        with patch.object(library, "activity_ready", return_value=True):
            cfg = library.options(data, self.models)
            self.assertTrue(cfg["phrase"])
            self.assertFalse(
                library.options(dict(data, phrase=False), self.models)["phrase"]
            )
            self.assertNotIn(
                "phrase",
                library.options(dict(data, version="6.2", phrase=True), self.models),
            )
            self.assertTrue(cfg["humming"])
            with self.assertRaisesRegex(ValueError, "Karaoke"):
                library.options(dict(data, solo=True), self.models)
        pcm = np.random.default_rng(6).normal(size=(44100, 2)).astype("float32")
        with (
            patch.object(worker, "load_audio", return_value=pcm),
            patch.object(worker, "cached_isolate", return_value=pcm),
        ):
            dry, _, side = worker.target(cfg, self.root, "cpu", with_side=True)
        np.testing.assert_allclose(dry, pcm.mean(1))
        np.testing.assert_allclose(side, (pcm[:, 0] - pcm[:, 1]) / 2)
        self.assertFalse((self.root / "lead.wav").exists())

    def test_v62_target_uses_stereo_mean_without_karaoke(self):
        from litesvc.web import worker

        pcm = np.random.default_rng(1).normal(size=(44100, 2)).astype("float32")
        cfg = dict(self.cfg, version="6.2", separate=True, vocal_only=True)
        with (
            patch.object(worker, "load_audio", return_value=pcm),
            patch.object(worker, "cached_isolate", return_value=pcm * 0.7),
            patch.object(worker, "lead", side_effect=AssertionError),
        ):
            dry, back = worker.target(cfg, self.root, "cpu")
        np.testing.assert_allclose(dry, (pcm * 0.7).mean(1))
        np.testing.assert_allclose(back, pcm - pcm * 0.7)
        self.assertFalse((self.root / "lead.wav").exists())

    def test_solo_keeps_rejected_singers_out_of_backing(self):
        from litesvc.web import worker, stems
        import soundfile as sf

        x = np.sin(np.arange(44100) * 0.04).astype("float32")[:, None].repeat(2, axis=1)
        cfg = dict(self.cfg, separate=True, solo=True)
        with (
            patch.object(worker, "load_audio", return_value=x),
            patch.object(worker, "cached_isolate", return_value=x * 0.7),
            patch.object(stems, "solo", return_value=x * 0.4),
        ):
            dry, back = worker.target(cfg, self.root, "cpu")
        np.testing.assert_allclose(dry, x[:, 0] * 0.4)
        np.testing.assert_allclose(back, x - x * 0.7)
        np.testing.assert_allclose(sf.read(self.root / "lead.wav")[0], dry)

    def test_solo_cache_is_separate_and_overlap_preserves_length(self):
        import torch
        from litesvc.web import stems

        x = (
            np.random.default_rng(6)
            .normal(0, 0.02, (9 * 44100 + 71, 2))
            .astype("float32")
        )
        y = stems._render(x, "cpu", torch.nn.Identity(), True)
        np.testing.assert_allclose(y, x, atol=1e-7)
        with (
            patch.object(stems, "TRACK_CACHE", self.root),
            patch.object(stems, "_solo", return_value=x * 0.5) as render,
            patch.object(stems, "isolate", return_value=x),
        ):
            stems.cached_isolate(x, "cpu")
            stems.solo(x, "cpu")
            np.testing.assert_allclose(stems.solo(x, "cpu"), x * 0.5)
            self.assertEqual(render.call_count, 1)

    def test_vocal_only(self):
        from litesvc.web import worker

        audio = np.sin(np.arange(44100) * 0.05).astype("float32") * 0.1
        cfg = library.options(dict(self.cfg, vocal_only=True), self.models)
        library.save(self.root / "request.json", cfg)
        with (
            patch.object(
                worker, "load_audio", return_value=np.stack([audio, audio], 1)
            ),
            patch.object(worker, "cached_isolate", side_effect=lambda x, d: x),
            patch.object(worker, "voices", return_value={"test": {"name": "test"}}),
            patch.object(worker, "convert", return_value=audio),
            patch.object(worker, "mix", side_effect=AssertionError),
        ):
            worker.main(self.root)
        self.assertEqual(
            [p.name for p in self.root.glob("*.wav") if p.name != "歌.wav"],
            ["vocal.wav"],
        )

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
        for old in ("3.5", "4", "4.1", "5", "5.1", "7C"):
            with self.subTest(version=old), self.assertRaises(ValueError):
                library.options(dict(self.cfg, version=old), self.models)

    @patch.object(library, "v6_ready", lambda: True)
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
        models = {}
        cfg = library.options(self.cfg, models)
        self.assertEqual(cfg["v6_settings"]["joint"], 123)
        self.assertEqual(cfg["v6_settings"]["fusion_lr"], 0.0004)
        self.assertEqual(cfg["v6_settings"]["warm"], 400)
        self.assertEqual(cfg["v6_settings"]["harmonic_weight"], 0.03)
        mixed = library.options(dict(self.cfg, kind="mixed", harmonic_weight=0), models)
        self.assertEqual(mixed["v6_settings"]["harmonic_weight"], 0)
        for key, value in [
            ("harmonic_weight", -1),
            ("harmonic_weight", "nan"),
            ("interval", 0),
            ("batch_size", 1.5),
            ("role_lr", "nan"),
        ]:
            with self.assertRaises(ValueError):
                library.options({**self.cfg, key: value}, models)

    def test_v6_without_any_legacy_role(self):
        with patch.object(library, "ROOT", self.root):
            self.assertFalse(library.v6_ready())
            for name in (
                "rvc/f0G40k.pth",
                "rvc/f0D40k.pth",
                "rvc/configs/v1/40k.json",
                "rvc/infer/lib/infer_pack/models.py",
                "rvc/infer/lib/train/losses.py",
                "checkpoints/small.pt",
                "checkpoints/rmvpe.onnx",
                "checkpoints/vec-768-layer-12.onnx",
                "checkpoints/ja/model_q4.onnx",
            ):
                p = self.root / "tools" / name
                p.parent.mkdir(exist_ok=True, parents=True)
                p.touch()
            self.assertTrue(library.v6_ready())
            self.cfg.update(
                version="6",
                action="train",
                folder=str(self.root),
                role="new",
                kind="speech",
            )
            self.assertEqual(library.options(self.cfg, {})["role"], "new")
            for key in ("alice", "bob"):
                bundle = self.root / "model" / key
                bundle.mkdir(parents=True)
                library.save(
                    bundle / "v6-role.json", dict(voice=key, format="independent-v1")
                )
                for name in ("base.json", "generator.ts", "v6.pt"):
                    (bundle / name).touch()
            roles = library.voices()
            for key in ("alice", "bob"):
                self.assertEqual(roles[key]["bundle"], self.root / "model" / key)
                self.assertEqual(
                    roles[key]["checkpoint"], self.root / "model" / key / "v6.pt"
                )
            (bundle / "generator.ts").unlink()
            self.assertEqual(set(library.voices()), {"alice"})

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

    @patch.object(library, "v6_ready", lambda: True)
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
        cfg = library.options(self.cfg, {})
        self.assertTrue(cfg["sidecars"])
        self.assertTrue(cfg["auto_lyrics"])
        self.assertTrue(cfg["clean_lrc"])
        self.assertTrue(cfg["sync_lyrics"])
        for opt in ({"sidecars": False}, {"clean_lrc": False}):
            self.assertFalse(library.options({**self.cfg, **opt}, {})["clean_lrc"])
        self.assertEqual(cfg["v6_settings"]["adv_weight"], 0.012)
        self.assertNotIn("lyrics", cfg)
        with self.assertRaises(ValueError):
            library.options({**self.cfg, "ctc_weight": "-1"}, {})

    @patch.object(library, "v6_ready", lambda: True)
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
                {},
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

    def test_catalog_only_publishes_complete_diction_and_v36_bundles(self):
        folder = self.root / "model" / "new"
        folder.mkdir(parents=True)
        for name in ("v6.pt", "base.json", "generator.ts"):
            (folder / name).touch()
        library.save(
            folder / "v6-role.json",
            dict(
                voice="new",
                format="independent-v1",
                settings=dict(content="role-contentvec-v1"),
            ),
        )
        old = folder.parent / "old"
        old.mkdir()
        library.save(
            old / "voice.json",
            dict(version="7C", model="nsf-v1", voice="old", center_hz=255),
        )
        for name in (
            "best.pt",
            "diffusion.pt",
            "small.pt",
            "rmvpe.onnx",
            "vocoder.oudep",
            "bank.pt",
        ):
            (old / name).touch()
        with (
            patch.object(library, "ROOT", self.root),
            patch.object(server, "ROOT", self.root),
            patch.object(server, "RUNS", self.root),
        ):
            self.assertEqual(server.catalog()["models"], [])
            info = library.read(folder / "v6-role.json")
            info["settings"].update(
                articulation="role-phone-film-v1", generator="rvc-onset-v1"
            )
            library.save(folder / "v6-role.json", info)
            (folder / "diction36.pt").touch()
            self.assertEqual(server.catalog()["models"], [])
            (folder / "transitions36.pt").touch()
            catalog = server.catalog()
            library.save(old / "voice.json", dict(model="nsf-v1", voice="old"))
            self.assertEqual(set(server.studio_voices()), {"old", "new"})
        self.assertEqual([r["id"] for r in catalog["models"]], ["new"])
        self.assertTrue(catalog["models"][0]["only6"])
        self.assertEqual(catalog["models"][0]["content"], "role-contentvec-v1")
        self.assertIn("harmonic_weight", catalog["v6Extra"])

    @patch.object(library, "lead_ready", lambda: True)
    @patch.object(library, "humming_ready", lambda: True)
    @patch.object(library, "activity_ready", lambda: True)
    @patch.object(library, "v6_ready", lambda: True)
    def test_studio_requires_enhancement_for_new_training_and_covers(self):
        role = dict(
            v6=True,
            labels=[],
            role="test",
            independent=True,
            diction36=True,
            checkpoint="v6.pt",
            settings=dict(
                content="role-contentvec-v1",
                articulation="role-phone-film-v1",
                generator="rvc-onset-v1",
            ),
        )
        with patch.object(server, "studio_voices", lambda: dict(test=role)):
            for retired in ("6", "6.2", "6.3", "6.4", "7C"):
                with self.assertRaisesRegex(ValueError, "已停用"):
                    server.studio_options(dict(self.cfg, version=retired))
            cover = dict(self.cfg, version="6.5", label="")
            for action in ("train", "pipeline", "cover", "preview"):
                cfg = server.studio_options(
                    dict(
                        cover,
                        action=action,
                        role="test",
                        folder=str(self.root),
                        kind="dry",
                    )
                )
                self.assertTrue(cfg["diction36"])
                self.assertTrue(cfg["phrase"])
            self.assertNotIn(
                "diction36", server.studio_options(dict(cover, action="split"))
            )
        with patch.object(server, "studio_voices", lambda: self.models):
            self.assertEqual(server.studio_options(self.cfg)["label"], "03")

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
