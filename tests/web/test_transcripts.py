import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import torch
from litesvc.web.transcripts import Transcripts, MARK
from litesvc.web.worker import cover_guide


class TranscriptTest(unittest.TestCase):
    def test_generated_cover_lyrics_stay_in_job(self):
        with TemporaryDirectory() as d:
            run = Path(d) / "job"
            run.mkdir()
            source = Path(d) / "demo.wav"
            seg = dict(
                start=0,
                end=1,
                text="あ",
                avg_logprob=-0.3,
                no_speech_prob=0.1,
                compression_ratio=1,
            )
            z = np.zeros((50, 48))
            z[9, 4] = 14
            with (
                patch.object(Transcripts, "recognize", return_value=[seg]),
                patch("litesvc.web.transcripts.segment_logits", return_value=z),
            ):
                g = cover_guide(
                    dict(source=str(source), cover_auto=True),
                    np.zeros(44100),
                    "cpu",
                    run,
                )
            self.assertAlmostEqual(float(g[:, 1].max()), 0.3, places=4)
            self.assertTrue((run / "cover-lyrics/target.lrc").is_file())
            self.assertFalse(source.with_suffix(".lrc").exists())

    def test_legacy_lrc_job_defaults_to_clean_sync_and_honors_opt_out(self):
        with TemporaryDirectory() as d:
            run = Path(d)
            path = run / "closing.lrc"
            path.write_text("[00:00.00]作词 : a", encoding="utf8")
            cfg = dict(lyrics=str(path))
            x = np.zeros(44100)
            with (
                patch.object(Transcripts, "recognize", return_value=[{}]) as recognize,
                patch("litesvc.web.clean_lrc.process") as process,
                patch("litesvc.web.transcripts.lyric_guide") as raw,
            ):
                cover_guide(cfg, x, "cpu", run)
                self.assertEqual(process.call_args.kwargs["segments"], [{}])
                raw.assert_not_called()
                cover_guide(dict(cfg, cover_sync=False), x, "cpu", run)
                self.assertIsNone(process.call_args.kwargs["segments"])
                cover_guide(dict(cfg, cover_clean=False), x, "cpu", run)
                raw.assert_called_once()
                recognize.assert_called_once()

    def test_explicit_lyrics_are_never_replaced(self):
        with TemporaryDirectory() as d:
            run = Path(d)
            p = run / "song.lrc"
            p.write_text("[00:00.00]あ", encoding="utf8")
            cfg = dict(lyrics=str(p), cover_clean=True, cover_sync=True)
            with (
                patch.object(Transcripts, "recognize", return_value=[{}]),
                patch("litesvc.web.clean_lrc.process") as process,
            ):
                cover_guide(cfg, np.zeros(44100), "cpu", run)
                self.assertFalse(process.call_args.kwargs["allow_search"])
                self.assertEqual(process.call_args.kwargs["segments"], [{}])
                cover_guide(dict(cfg, cover_sidecar=True), np.zeros(44100), "cpu", run)
                self.assertTrue(process.call_args.kwargs["allow_search"])

    def test_auto_and_manual(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "clip.wav"
            lrc = p.with_suffix(".lrc")
            x = np.zeros(44100)
            t = Transcripts(Path(d), "cpu", True)
            seg = dict(
                start=0,
                end=1,
                text="あ",
                avg_logprob=-0.2,
                no_speech_prob=0.1,
                compression_ratio=1,
            )
            z = np.zeros((50, 48))
            z[9, 4] = 14
            with (
                patch.object(t, "recognize", return_value=[seg]) as recog,
                patch("litesvc.web.transcripts.segment_logits", return_value=z),
                patch("litesvc.acoustic.v6_lyrics.segment_logits", return_value=z),
            ):
                g = t.guide(p, x)
                self.assertTrue(lrc.read_text(encoding="utf8").startswith(MARK))
                self.assertAlmostEqual(float(g[:, 1].max()), 0.3, places=4)
                torch.testing.assert_close(g, t.guide(p, x))
                manual = "[00:00.00]あ"
                lrc.write_text(manual, encoding="utf8")
                self.assertGreater(t.guide(p, x)[:, 1].max(), 0.99)
                self.assertEqual(lrc.read_text(encoding="utf8"), manual)
                recog.assert_called_once()
                seg["no_speech_prob"] = 0.95
                self.assertIsNone(t.guide(p.with_name("silent.wav"), x))
                self.assertFalse(p.with_name("silent.lrc").exists())
