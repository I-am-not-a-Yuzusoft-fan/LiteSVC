import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from litesvc.web.clean_lrc import clean, pronunciation
from litesvc.web.lyric_sync import sync, matches
from litesvc.web.transcripts import Transcripts


class CleanTrainingLyrics(unittest.TestCase):
    def test_sync_merged_segment_and_repeated_lines(self):
        phrase = [4, 5, 6, 7, 8, 21]
        labels = [phrase, [], phrase]
        rows = [(800, "a"), (900, ""), (1000, "a")]
        z = np.full((600, 48), -12.0)
        z[:, 0] = 0
        for start in (20, 190):
            for i, k in enumerate(phrase):
                z[start + 4 * i, k] = 12
        seg = dict(
            text="both",
            start=0,
            end=6,
            avg_logprob=-0.2,
            no_speech_prob=0.1,
            compression_ratio=1,
        )
        moved, info = sync(rows, labels, [seg], z, 1200, lambda t: phrase * 2)
        self.assertEqual([s for a, s in moved], ["a", "", "a"])
        self.assertEqual(moved[0][0], 26)
        self.assertEqual(moved[-1][0], 366)
        self.assertTrue(moved[0][0] < moved[1][0] < moved[2][0])
        self.assertEqual(info[0]["timing"], "verified")
        self.assertEqual(info[2]["timing"], "verified")
        for bad in (dict(avg_logprob=-2), dict(start=8, end=12)):
            self.assertEqual(
                sync(rows, labels, [{**seg, **bad}], z, 1200, lambda t: phrase * 2)[0],
                rows,
            )
        self.assertEqual(
            matches([4, 5, 6, 7], [4, 9, 8, 6, 7]), {0: 0, 1: 1, 2: 3, 3: 4}
        )

    def test_cross_file_selection_needs_multiple_verified_lines(self):
        from litesvc.web.clean_lrc import align_rows

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / "out"
            path = root / "a.lrc"
            path.write_text("original")
            rows = [(0, "あ")]
            other = [(i * 100, "い") for i in range(5)]
            z = np.zeros((250, 48))
            z[10::50, 5] = 12

            def fake(lines, *args):
                return lines, [dict(timing="verified", offset=0) for _ in lines]

            segments = [dict(text="あ")]
            with (
                patch("litesvc.web.lyric_sync.sync", side_effect=fake),
                patch(
                    "litesvc.web.clean_lrc.candidates",
                    return_value=[(0.65, root / "b.lrc", other, [])],
                ),
            ):
                align_rows(path, rows, [], 500, out, z, segments)
            data = json.loads((out / "a.json").read_text(encoding="utf8"))
            self.assertEqual(data["source"], "b.lrc")
            self.assertEqual(len(data["lines"]), 5)
            self.assertEqual(path.read_text(), "original")
            with (
                patch("litesvc.web.lyric_sync.sync", side_effect=fake),
                patch(
                    "litesvc.web.clean_lrc.candidates",
                    return_value=[
                        (0.65, root / "b.lrc", other, []),
                        (0.64, root / "c.lrc", other, []),
                    ],
                ),
            ):
                align_rows(path, rows, [], 500, out, z, segments)
            self.assertEqual(
                json.loads((out / "a.json").read_text(encoding="utf8"))["source"],
                "a.lrc",
            )

    def test_mixed_readings(self):
        self.assertEqual(
            pronunciation("ここから Once Again"), "ここから ワンス アゲイン"
        )
        self.assertEqual(pronunciation("I hope so"), "アイ ホープ ソー")

    def test_group_by_centisecond_and_keep_pauses(self):
        raw = """[00:00.00] 作词 : a
[00:02.10]春天
[00:02.100]春(はる)が来た
[00:05.00]
[00:05.00]【春天】
[00:06.00][00:09.00]あおい
[00:06.00]蓝色
[00:11.10]end"""
        rows, removed = clean(raw, "song")
        self.assertEqual(
            rows,
            [
                (210, "春が来た"),
                (500, ""),
                (600, "あおい"),
                (900, "あおい"),
                (1110, ""),
            ],
        )
        self.assertTrue(removed)
        self.assertEqual(clean("[00:01.00]明日", "song")[0], [(100, "明日")])

    def test_keep_original_skip_one_line_and_save_alignment(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            folder = root / "sample"
            folder.mkdir()
            src = folder / "track.wav"
            lrc = src.with_suffix(".lrc")
            raw = "[00:00.00]啊\n[00:00.00]あ\n[00:00.41]い\n[00:00.70]\n"
            lrc.write_text(raw, encoding="utf-8-sig")
            before = lrc.read_bytes()
            t = Transcripts(root, "cpu", False, clean_dir=root / "cleaned", root=root)
            logits = np.zeros((20, 48))
            logits[1, 4] = 15
            logits[:, 0] = 5
            with patch("litesvc.web.clean_lrc.segment_logits", return_value=logits):
                guide = t.guide(src, np.zeros(44100))
            self.assertTrue(torch.any(guide[:41, 1]))
            self.assertFalse(torch.any(guide[41:, 1]))
            out = root / "cleaned/sample"
            self.assertEqual(lrc.read_bytes(), before)
            self.assertNotIn("啊", (out / "track.lrc").read_text(encoding="utf8"))
            self.assertIn("\ta\t", (out / "track.tsv").read_text(encoding="utf8"))
            report = json.loads((out / "track.json").read_text(encoding="utf8"))
            self.assertEqual(
                [r["status"] for r in report["lines"]], ["aligned", "skipped"]
            )
