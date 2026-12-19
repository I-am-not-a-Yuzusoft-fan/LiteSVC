import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from litesvc.acoustic import v6_lyrics as lyrics, v6_pitch as pitch, v6_loss as loss
from litesvc.acoustic.v6 import Singer, Reader, PhoneCritic, prosody
from litesvc.acoustic.v6_train import batch
from litesvc.acoustic.spectral_loss import SpectralLoss


def logits(sequence):
    x = np.full((len(sequence), 48), -7.0)
    x[np.arange(len(sequence)), sequence] = 7.0
    return x


class Lyrics(unittest.TestCase):
    def test_repeated_vowels_require_blank(self):
        ids = lyrics.tokens("ああ")
        x = logits([0, 4, 4, 0, 4, 0])
        guided = lyrics.align(x, 12, ids)
        self.assertEqual(guided[:, 3].nonzero().flatten().tolist(), [3, 9])
        self.assertLess(lyrics.align(x, 12)[:, 1].max(), guided[:, 1].max())
        with self.assertRaises(ValueError):
            lyrics.align(x[:2], 4, ids)

    def test_explicit_sequence_can_override_acoustic_peak(self):
        x = logits([0, 5, 0, 21, 0, 4, 0])
        x[3, 17] = 8.0
        guided = lyrics.align(x, 14, lyrics.tokens("いま"))
        self.assertEqual(guided[7, 0], 21)
        self.assertEqual(lyrics.align(x, 14)[7, 0], 17)
        self.assertEqual(lyrics.tokens("アガリ"), lyrics.tokens(phones="a g a r i"))
        with self.assertRaises(ValueError):
            lyrics.align(x, 14, [12, 12, 12])
        with self.assertRaises(ValueError):
            lyrics.tokens(phones="a unknown")

    def test_force_preserves_order_and_sidecar_formats(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            lab = root / "sample.lab"
            lab.write_text("a g a r i", encoding="utf8")
            txt = root / "sample.txt"
            txt.write_text("あがり", encoding="utf-8-sig")
            self.assertEqual(lyrics.transcript(txt), lyrics.transcript(lab))
            ids = lyrics.transcript(txt)
            g = lyrics.align(logits([0, 4, 12, 4, 23, 5, 0]), 14, ids)
            lyrics.save_alignment(g, root / "out.tsv")
            items = (root / "out.tsv").read_text().splitlines()[1:]
            self.assertEqual([v.split("\t")[1] for v in items], lab.read_text().split())

    def test_timed_lab_locks_phones_only_inside_annotated_spans(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "song.lab"
            path.write_text("0.10 0.34 i\n0.34 0.42 m\n0.42 0.70 a\n", encoding="utf8")
            guide = lyrics.lyric_guide(np.zeros(44100), path, None)
            self.assertEqual(guide[guide[:, 3] > 0, 3].tolist(), lyrics.tokens("いま"))
            self.assertEqual(guide[34, 2], 1)
            self.assertTrue((guide[10:70, 1] == 1).all())
            self.assertFalse(guide[:10].any() or guide[70:].any())
            for value in ("0 .02 a\n.01 .04 i", "0 1.4 i", "0 .01 i", "0 .2 typo"):
                path.write_text(value)
                with self.assertRaises(ValueError):
                    lyrics.lyric_guide(np.zeros(44100), path, None)

    def test_line_times_and_rest(self):
        with TemporaryDirectory() as d:
            path = Path(d) / "song.lrc"
            path.write_text("[00:00.10]あ\n[00:00.40]\n", encoding="utf8")
            with patch.object(lyrics, "segment_logits", return_value=logits([0, 4, 0])):
                g = lyrics.lyric_guide(np.zeros(44100), path, None)
            self.assertEqual(g[:, 3].nonzero().item(), 13)
            self.assertFalse(g[:10].any() or g[40:].any())


class Melody(unittest.TestCase):
    def test_harmony_and_real_lower_voice(self):
        n = 90
        t = np.arange(n * 441) / 44100

        def tone(hz):
            return sum(np.sin(2 * np.pi * t * hz * k) / k for k in range(1, 6))

        hi, lo = 270, 245
        scores = np.zeros((n, 360), np.float32)
        scores[:, hi] = 0.8
        scores[25:55, hi] = 0.06
        scores[25:55, lo] = 0.83
        scores[60:66] = 0
        y = tone(pitch.HZ[hi]) + 0.15 * tone(pitch.HZ[lo])
        f = pitch.track(scores, y)["f0"]
        self.assertTrue((np.abs(f[28:50] - pitch.HZ[hi]) < 12).all())
        self.assertFalse(f[60:66].any())
        low = tone(pitch.HZ[lo]) + 0.1 * tone(pitch.HZ[hi])
        scores[:] = 0
        scores[:, lo] = 0.9
        np.testing.assert_allclose(
            pitch.track(scores, low)["f0"], pitch.HZ[lo], rtol=1e-4
        )

    def test_whole_song_crosses_context_boundary(self):
        class Tracker:
            def salience(self, audio):
                scores = np.zeros(((len(audio) + 159) // 160, 360), np.float32)
                scores[:, 245] = 0.95
                return scores

        x = np.sin(2 * np.pi * pitch.HZ[245] * np.arange(1050 * 441 + 20) / 44100)
        result = pitch.timeline(x, Tracker())
        self.assertEqual(len(result["f0"]), 1050)
        np.testing.assert_allclose(result["f0"], pitch.HZ[245], rtol=1e-4)

    def test_real_note_change_and_glide(self):
        idx = np.r_[np.arange(210, 245), np.full(50, 270)]
        scores = np.zeros((len(idx), 360), np.float32)
        scores[np.arange(len(idx)), idx] = 0.8
        hz = pitch.HZ[idx]
        wave = np.sin(2 * np.pi * np.repeat(hz, 441).cumsum() / 44100)
        np.testing.assert_allclose(pitch.track(scores, wave)["f0"], hz, rtol=1e-4)


class Training(unittest.TestCase):
    def test_contrast_penalizes_misplaced_high_band(self):
        from litesvc.acoustic.v6_train import clarity_loss

        x = torch.zeros(1, 10, 80)
        x[:, :3, 51:66] = 2
        self.assertEqual(float(clarity_loss(x, x)[0]), 0)
        shifted = x.flip(1).requires_grad_()
        t, e = clarity_loss(shifted, x)
        self.assertEqual(float(e), 0)
        t.backward()
        self.assertGreater(float(shifted.grad.abs().sum()), 0)

    def test_rvc_alignment(self):
        from litesvc.acoustic.v6_rvc import crop

        f = torch.arange(90)
        c, frequency, audio, lengths, sid = crop(
            [(f[:, None], f, f.repeat_interleave(400))], "cpu", False
        )
        torch.testing.assert_close(c[:, :, 0], frequency)
        torch.testing.assert_close(frequency, audio[:, ::400])
        self.assertEqual(lengths.item(), 64)
        self.assertEqual(sid.item(), 0)

    def test_independent_role_rejects_mismatched_name_or_checkpoint(self):
        from litesvc.acoustic.v6_train import write_profile
        from litesvc.acoustic.v6_decode import synthesize

        with TemporaryDirectory() as tmp:
            bundle = Path(tmp)
            manifest = bundle / "samples.json"
            manifest.write_text("[]")
            (bundle / "base.json").write_text("{}")
            checkpoint = bundle / "v6.pt"
            checkpoint.write_bytes(b"first")
            write_profile(bundle, "Sakura", manifest, {"joint": 320}, "speech")
            with self.assertRaisesRegex(ValueError, "角色配置"):
                synthesize(None, [], bundle, "cpu", voice="Rin")
            checkpoint.write_bytes(b"other")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                synthesize(None, [], bundle, "cpu", voice="Sakura")

    def test_voice_guidance_and_head_gradients(self):
        n = 64
        f = torch.full((1, n), 300.0)
        f[:, 9:15] = 0
        dyn = prosody(f[0], torch.ones(n), torch.randn(441 * n))[None]
        self.assertEqual(dyn[0, 15, 1], 0)
        net = Singer().eval()
        x = torch.randn(1, n, 768)
        guide = torch.ones(1, n, 4)
        guide[:, :, 0] = 5
        units, edge, mel, phone, _ = net(x, x, -x, f, dyn, guide)
        self.assertFalse(torch.equal(units, net(x, x, -x, f, dyn)[0]))
        (
            loss.classification(phone, guide)
            + mel.square().mean()
            + edge.square().mean()
            + units.square().mean()
        ).backward()
        for module in (
            net.pitch.input,
            net.energy.input,
            net.phone,
            net.embedding,
            net.residual[-1],
        ):
            self.assertGreater(module.weight.grad.abs().sum(), 0)

    def test_frozen_reader_and_critic_backpropagate_to_wave(self):
        y = torch.randn(1, 64 * 400, requires_grad=True)
        target = torch.randn_like(y)
        spectral = SpectralLoss("cpu")
        mel = spectral.logmel(y)
        g = torch.ones(1, 64, 4)
        g[:, :, 0] = 4
        g[:, 32:, 0] = 5
        g[:, :, 3] = 0
        g[0, 10, 3] = 4
        g[0, 40, 3] = 5
        reader = Reader().requires_grad_(False)
        ctc = loss.sequence(reader(mel), g)
        grad = torch.autograd.grad(ctc, y, retain_graph=True)[0]
        self.assertTrue(torch.isfinite(grad).all() and grad.abs().sum() > 0)
        critic = PhoneCritic()
        loss.adversary(critic, spectral.logmel(target), mel, g).backward()
        self.assertIsNone(y.grad)
        self.assertGreater(critic.emb.weight.grad.abs().sum(), 0)
        pitch_loss, energy = loss.dynamics_loss(
            y, target, torch.full((1, 64), 220.0), g.new_ones(1, 64, 7)
        )
        (pitch_loss + energy - critic(mel, g[:, :, 0].long()).mean()).backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertTrue(all(p.grad is None for p in reader.parameters()))

    def test_v6_uses_complete_hops_after_resampling(self):
        import soundfile as sf
        from litesvc.acoustic import v6_data

        with TemporaryDirectory() as d:
            root = Path(d)
            sf.write(root / "clip.wav", np.zeros(441 * 101 - 1), 44100)
            manifest = root / "manifest.json"
            manifest.write_text('[{"name":"clip.wav","split":"train"}]')
            features = iter(
                [
                    (
                        0,
                        441 * 101 - 1,
                        torch.zeros(50, 768),
                        torch.ones(101),
                        torch.ones(101),
                    )
                ]
            )
            with (
                patch.object(v6_data, "features", return_value=features),
                patch.object(v6_data, "Pitch"),
                patch.object(v6_data, "content_session"),
                patch.object(v6_data, "encoder"),
                patch.object(
                    v6_data, "semantic", side_effect=lambda _, x, n: torch.zeros(n, 768)
                ),
                patch.object(v6_data, "phone_logits", return_value=logits([0] * 50)),
            ):
                v6_data.prepare(manifest, root, root, root, "cpu")
            data = torch.load(root / "0000.pt", weights_only=True)
            self.assertEqual(len(data["w"]), 100)
            self.assertEqual(
                prosody(data["f"], data["confidence"], data["audio"]).shape, (100, 7)
            )

    def test_mixed_window_alignment(self):
        x = torch.arange(600)
        row = [x, x, x, x, x, x, x.repeat_interleave(400)]
        for n in [64, 128, 256, 512]:
            b = batch([row], [0], "cpu", length=n)
            torch.testing.assert_close(b[0], b[-1][:, ::400])
