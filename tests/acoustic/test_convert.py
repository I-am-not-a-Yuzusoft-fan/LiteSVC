import os
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf


class Convert(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.source = self.root / "voice.wav"
        self.out = self.root / "result"

    def convert(self, bundle, *options):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "litesvc",
                "convert",
                self.source,
                self.out,
                "--bundle",
                bundle,
                *options,
            ],
            capture_output=True,
            text=True,
            encoding="utf8",
            errors="replace",
        )

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_restore_missing_central_note_without_importing_side_vocals(self):
        sr = 44100
        t = np.arange(3 * sr) / sr
        lead = 0.18 * np.sin(2 * np.pi * 470 * t)
        side = 0.15 * np.sin(2 * np.pi * 294 * t)
        full = np.column_stack([lead, lead])
        full[t >= 2] = np.column_stack([side[t >= 2], np.zeros(sr)])
        sf.write(self.source, np.where(t < 1, lead, 0), sr)
        guide = self.root / "vocals.wav"
        sf.write(guide, full, sr)
        result = self.convert(os.environ["LITESVC_NSF"], "--vocal-guide", guide)
        self.assertEqual(result.returncode, 0, result.stderr)
        y, rate = sf.read(self.out / "converted.wav")
        self.assertEqual((len(y), rate), (len(t), sr))
        middle = y[(t > 1.2) & (t < 1.8)]
        self.assertGreater(middle.std(), 0.55 * y[:sr].std())
        # A target formant can make the second harmonic louder than F0.
        spectrum = abs(np.fft.rfft(middle * np.hanning(len(middle)), sr))
        self.assertAlmostEqual(np.argmax(spectrum[:650]), 470, delta=8)
        self.assertGreater(spectrum[462:479].max(), 0.03 * spectrum.max())
        self.assertLess(y[t > 2.2].std(), 0.03 * middle.std())

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_natural_preserves_high_and_low_tuning_without_filling_a_rest(self):
        sr = 44100
        t = np.arange(sr) / sr
        notes = [193.5, 523.25]
        harmonics = [
            sum(0.22 * np.sin(2 * np.pi * f * k * t) / k for k in range(1, 9))
            for f in notes
        ]
        y = np.concatenate([harmonics[0], t * 0, harmonics[1]])
        sf.write(self.source, y, sr)
        result = self.convert(
            os.environ["LITESVC_NSF"], "--natural", "--repair-octaves"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        trace = json.loads((self.out / "pitch.json").read_text())
        used = np.array(trace["used"])
        seconds = np.arange(len(used)) * trace["hop_seconds"]
        audio, rate = sf.read(self.out / "converted.wav")
        self.assertEqual((rate, len(audio)), (sr, len(y)))
        for i, hz in enumerate(notes):
            f = used[(seconds > 2 * i + 0.2) & (seconds < 2 * i + 0.8)]
            self.assertLess(np.median(abs(f - hz)), 0.6)
            note = audio[2 * i * sr : (2 * i + 1) * sr]
            self.assertGreater(note.std(), 0.2 * audio.std())
        self.assertLess(audio[int(sr * 1.2) : int(sr * 1.8)].std(), 0.01 * audio.std())

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_natural_keeps_a_short_fricative_above_16_khz(self):
        from scipy.signal import butter, sosfilt

        sr = 44100
        t = np.arange(2 * sr) / sr
        y = 0.2 * np.sin(2 * np.pi * 220 * t)
        pulse = np.random.default_rng(5).normal(size=sr // 10)
        pulse = sosfilt(butter(4, [17000, 18800], "band", fs=sr, output="sos"), pulse)
        y[sr : sr + len(pulse)] = 0.4 * pulse * np.hanning(len(pulse))
        sf.write(self.source, y, sr)
        result = self.convert(os.environ["LITESVC_NSF"], "--natural")
        self.assertEqual(result.returncode, 0, result.stderr)
        signal, _ = sf.read(self.out / "converted.wav")
        part = signal[sr : sr + len(pulse)]
        energy = abs(np.fft.rfft(part)) ** 2
        self.assertGreater(energy[1700:1880].sum(), 0.4 * energy.sum())
        self.assertGreater(part.std(), 0.1 * signal.std())

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_target_only_keeps_note_without_copying_high_frequency_tone(self):
        sr = 44100
        t = np.arange(sr * 2) / sr
        note = sum(0.2 * np.sin(2 * np.pi * 330 * i * t) / i for i in range(1, 9))
        sf.write(self.source, note + 0.08 * np.sin(2 * np.pi * 18100 * t), sr)
        result = self.convert(os.environ["LITESVC_NSF"], "--target-only")
        self.assertEqual(result.returncode, 0, result.stderr)
        y, rate = sf.read(self.out / "converted.wav")
        self.assertEqual((len(y), rate), (len(t), sr))
        energy = abs(np.fft.rfft(y[sr // 2 : sr + sr // 2] * np.hanning(sr))) ** 2
        self.assertLess(energy[18095:18106].sum(), 0.0001 * energy.sum())
        self.assertGreater(energy[322:339].sum(), 0.005 * energy.sum())
        info = json.loads((self.out / "conversion.json").read_text())
        self.assertFalse(info["excitation"])
        self.assertTrue(info["target_only"])

    def test_silent_input(self):
        sf.write(self.source, np.zeros(24000), 24000)
        result = self.convert(self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("silent", result.stderr)

    def test_public_weights_reject_retrieval_before_loading_private_files(self):
        sf.write(self.source, np.sin(np.arange(24000) * 0.05), 24000)
        (self.root / "voice.json").write_text(
            json.dumps({"voice": "Lan", "model": "nsf-weights-v1", "sha256": {}})
        )
        result = self.convert(self.root, "--retrieval", "0.5")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--retrieval 0", result.stderr)
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(os.getenv("LITESVC_PUBLIC"), "requires release weights")
    def test_public_bundle_converts_without_private_reference_or_bank(self):
        bundle = Path(os.environ["LITESVC_PUBLIC"])
        self.assertFalse((bundle / "bank.pt").exists())
        self.assertFalse((bundle / "listen/01-original.wav").exists())
        sf.write(self.source, np.sin(np.arange(24000) * 0.05), 24000)
        result = self.convert(
            bundle, "--target-only", "--diffusion", bundle / "diffusion.pt"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.out / "conversion.json").read_text())
        self.assertIsNone(report["reference"])
        self.assertFalse((self.out / "reference.wav").exists())
        self.assertEqual(report["retrieval"], 0)
        self.assertEqual(report["dictionary_frames"], 0)
        self.assertEqual(sf.info(self.out / "converted.wav").frames, 44100)

    def test_corrupt_input(self):
        self.source.write_bytes(b"broken")
        result = self.convert(self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cannot decode", result.stderr)

    def test_incompatible_checkpoint(self):
        sf.write(self.source, np.sin(np.arange(24000) * 0.05), 24000)
        (self.root / "xl.pt").write_bytes(b"broken")
        result = self.convert(self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("incompatible checkpoint", result.stderr)

    @unittest.skipUnless(os.getenv("LITESVC_BUNDLE"), "requires selected-v4")
    def test_full_original_pitch_conversion(self):
        t = np.arange(240137) / 24000
        sf.write(self.source, 0.3 * np.sin(2 * np.pi * 220 * t), 24000)
        result = self.convert(os.environ["LITESVC_BUNDLE"])
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.out / "conversion.json").read_text())
        self.assertEqual(report["semitones"], 0)
        y, sr = sf.read(self.out / "converted.wav")
        self.assertEqual((sr, y.shape), (24000, (240137,)))
        self.assertTrue(np.isfinite(y).all() and y.std() > 1e-5)
        self.assertEqual(
            (self.out / "source.wav").read_bytes(), self.source.read_bytes()
        )
        self.assertNotEqual(
            (self.out / "reference.wav").read_bytes(), self.source.read_bytes()
        )

    @unittest.skipUnless(os.getenv("LITESVC_BUNDLE"), "requires selected-v4")
    def test_reference_cannot_stand_in_for_external_voice(self):
        bundle = Path(os.environ["LITESVC_BUNDLE"])
        self.source.write_bytes((bundle / "listen/01-original.wav").read_bytes())
        result = self.convert(bundle)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("independent", result.stderr)

    @unittest.skipUnless(os.getenv("LITESVC_BUNDLE"), "requires selected-v4")
    def test_focus_lead_attenuates_panned_harmony(self):
        t = np.arange(48000) / 24000
        lead = 0.25 * np.sin(2 * np.pi * 220 * t)
        harmony = 0.24 * np.sin(2 * np.pi * 330 * t)
        sf.write(self.source, np.column_stack([lead + harmony, lead]), 24000)
        result = self.convert(os.environ["LITESVC_BUNDLE"], "--focus-lead")
        self.assertEqual(result.returncode, 0, result.stderr)
        y, sr = sf.read(self.out / "lead.wav")
        self.assertEqual((sr, y.shape), (24000, lead.shape))
        spectrum = abs(np.fft.rfft(y))
        self.assertLess(spectrum[660], spectrum[440] * 0.15)
        self.assertGreater(spectrum[440], 4000)
        self.assertEqual(
            (self.out / "source.wav").read_bytes(), self.source.read_bytes()
        )

    @unittest.skipUnless(os.getenv("LITESVC_BUNDLE"), "requires selected-v4")
    def test_octave_repair_preserves_sustained_note(self):
        t = np.arange(72000) / 24000
        f = np.where(((t >= 1) & (t < 1.05)) | (t >= 2), 220, 440)
        sf.write(self.source, 0.3 * np.sin(2 * np.pi * np.cumsum(f) / 24000), 24000)
        result = self.convert(os.environ["LITESVC_BUNDLE"], "--repair-octaves")
        self.assertEqual(result.returncode, 0, result.stderr)
        trace = json.loads((self.out / "pitch.json").read_text())
        before, after = np.array(trace["raw"]), np.array(trace["used"])
        self.assertLess(before[94:99].min(), 260)
        self.assertGreater(after[94:99].min(), 380)
        self.assertAlmostEqual(np.median(after[210:250]), 220, delta=5)

    @unittest.skipUnless(os.getenv("LITESVC_BUNDLE"), "requires selected-v4")
    def test_selective_repair_downweights_conflicting_harmonics(self):
        t = np.arange(96000) / 24000
        y = 0.35 * np.sin(2 * np.pi * 220 * t) + 0.22 * (t >= 2) * np.sin(
            2 * np.pi * 330 * t
        )
        sf.write(self.source, y, 24000)
        result = self.convert(os.environ["LITESVC_BUNDLE"], "--selective-harmonics")
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.out / "conversion.json").read_text())
        strength = report["harmonic_strength"]
        self.assertGreater(np.median(strength[40:140]), 0.55)
        self.assertLess(np.median(strength[230:330]), np.median(strength[40:140]) - 0.1)

    @unittest.skipUnless(os.getenv("LITESVC_BUNDLE"), "requires selected-v4")
    def test_octave_repair_during_pitch_transition(self):
        t = np.arange(48000) / 24000
        f = np.where(t < 1, 410, np.where(t < 1.04, 195, 370))
        sf.write(self.source, 0.3 * np.sin(2 * np.pi * np.cumsum(f) / 24000), 24000)
        result = self.convert(os.environ["LITESVC_BUNDLE"], "--repair-octaves")
        self.assertEqual(result.returncode, 0, result.stderr)
        trace = json.loads((self.out / "pitch.json").read_text())
        self.assertLess(min(trace["raw"][94:98]), 220)
        self.assertGreater(min(trace["used"][94:98]), 345)

    def test_focus_lead_explains_mono_input_without_loading_weights(self):
        sf.write(self.source, np.sin(np.arange(24000) * 0.05), 24000)
        result = self.convert(self.root, "--focus-lead")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires stereo", result.stderr)

    @unittest.skipUnless(os.getenv("LITESVC_BUNDLE"), "requires selected-v4")
    def test_custom_voice_uses_its_own_reference_and_reports_identity(self):
        import hashlib
        import shutil

        base = Path(os.environ["LITESVC_BUNDLE"])
        bundle = self.root / "voice"
        for name in (
            "xl.pt",
            "wide.pt",
            "refiner/transient.pt",
            "refiner/training.json",
            "small.pt",
            "rmvpe.onnx",
            "vocos.bin",
        ):
            target = bundle / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / name, target)
        reference = bundle / "listen/01-original.wav"
        reference.parent.mkdir()
        t = np.arange(48000) / 24000
        sf.write(reference, 0.3 * np.sin(2 * np.pi * 330 * t), 24000)
        sf.write(self.source, 0.3 * np.sin(2 * np.pi * 220 * t), 24000)
        hashes = {}
        for f in bundle.rglob("*"):
            if f.is_file():
                with f.open("rb") as stream:
                    hashes[f.relative_to(bundle).as_posix()] = hashlib.file_digest(
                        stream, "sha256"
                    ).hexdigest()
        (bundle / "voice.json").write_text(
            json.dumps(dict(voice="demo", sha256=hashes))
        )
        result = self.convert(bundle)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            (self.out / "reference.wav").read_bytes(), reference.read_bytes()
        )
        report = json.loads((self.out / "conversion.json").read_text())
        self.assertEqual(report["voice"], "demo")
        self.assertEqual(
            report["sha256"]["listen/01-original.wav"], hashes["listen/01-original.wav"]
        )

    def test_incomplete_voice_manifest_reports_missing_component(self):
        sf.write(self.source, np.sin(np.arange(24000) * 0.05), 24000)
        (self.root / "voice.json").write_text(
            json.dumps({"voice": "demo", "sha256": {}})
        )
        result = self.convert(self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("voice.json", result.stderr)
        self.assertIn("xl.pt", result.stderr)

    def test_singing_bundle_requires_verified_pitch_vocoder(self):
        sf.write(self.source, 0.2 * np.sin(np.arange(24000) * 0.05), 24000)
        (self.root / "voice.json").write_text(
            json.dumps({"voice": "demo", "model": "nsf-v1", "sha256": {}})
        )
        (self.root / "vocoder.oudep").write_bytes(b"broken")
        result = self.convert(self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("vocoder.oudep", result.stderr)
        self.assertFalse(self.out.exists())

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_singing_conversion_uses_target_codes_without_source_harmonics(self):
        t = np.arange(64007) / 16000
        sf.write(self.source, 0.2 * np.sin(2 * np.pi * 220 * t), 16000)
        result = self.convert(os.environ["LITESVC_NSF"])
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.out / "conversion.json").read_text())
        self.assertFalse(report["excitation"])
        self.assertGreater(report["retrieval"], 0)
        self.assertEqual(report["semitones"], 0)
        y, sr = sf.read(self.out / "converted.wav")
        self.assertEqual(sr, 44100)
        self.assertEqual(len(y), 176419)
        self.assertTrue(np.isfinite(y).all() and y.std() > 0.0001)
        self.assertTrue((self.out / "reference.wav").exists())
        self.assertEqual(
            (self.out / "source.wav").read_bytes(), self.source.read_bytes()
        )

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_singing_dictionary_can_be_disabled_for_comparison(self):
        t = np.arange(24000) / 24000
        sf.write(self.source, 0.25 * np.sin(2 * np.pi * 330 * t), 24000)
        result = self.convert(os.environ["LITESVC_NSF"], "--retrieval", "0")
        self.assertEqual(result.returncode, 0, result.stderr)
        config = json.loads((self.out / "conversion.json").read_text())
        self.assertEqual(config["retrieval"], 0)
        self.assertEqual(config["dictionary_frames"], 0)
        self.assertGreater(sf.read(self.out / "converted.wav")[0].std(), 0.0001)

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_clarity_distinguishes_two_fricatives_above_encoder_bandwidth(self):
        from scipy.signal import butter, sosfilt

        sr = 44100
        rng = np.random.default_rng(12)
        t = np.arange(2 * sr) / sr
        y = 0.18 * np.sin(2 * np.pi * 245 * t)
        bands = [(3900, 5600), (9000, 11200)]
        for i, band in enumerate(bands):
            noise = rng.normal(size=sr // 5)
            noise = sosfilt(butter(5, band, "band", fs=sr, output="sos"), noise)
            start = i * sr + sr // 3
            y[start : start + len(noise)] = noise * np.hanning(len(noise)) * 0.32
        sf.write(self.source, y, sr)
        result = self.convert(os.environ["LITESVC_NSF"], "--clarity")
        self.assertEqual(result.returncode, 0, result.stderr)
        audio, rate = sf.read(self.out / "converted.wav")
        self.assertEqual((rate, len(audio)), (sr, len(y)))
        for i in range(2):
            z = audio[i * sr + int(sr * 0.38) : i * sr + int(sr * 0.48)]
            power = abs(np.fft.rfft(z * np.hanning(len(z)))) ** 2
            hz = np.fft.rfftfreq(len(z), 1 / sr)
            energy = [power[(hz >= lo) & (hz < hi)].sum() for lo, hi in bands]
            self.assertGreater(energy[i], 5 * energy[1 - i])
            self.assertGreater(z.std(), 0.08 * audio.std())

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_clarity_keeps_stable_vowels_periodic_in_the_presence_band(self):
        from scipy.signal import stft

        sr = 44100
        t = np.arange(2 * sr) / sr
        phase = 2 * np.pi * np.cumsum(330 + 6 * np.sin(10 * np.pi * t)) / sr
        y = np.zeros_like(t)
        for i in range(1, 25):
            formants = [(730, 120), (1100, 150), (2500, 220), (3700, 300)]
            gain = 0.08 + sum(
                np.exp(-0.5 * ((330 * i - f) / width) ** 2) for f, width in formants
            )
            y += gain * np.sin(i * phase) / i
        sf.write(self.source, 0.5 * y / np.max(abs(y)), sr)
        result = self.convert(os.environ["LITESVC_NSF"], "--clarity")
        self.assertEqual(result.returncode, 0, result.stderr)
        audio, rate = sf.read(self.out / "converted.wav")
        hz, _, z = stft(
            audio[rate // 4 : -rate // 4], rate, nperseg=2205, boundary=None
        )
        power = (abs(z) ** 2).sum(1)
        band = (hz > 1500) & (hz < 4000)
        between = abs(hz - np.round(hz / 330) * 330) > 95
        self.assertGreater(power[band].sum(), 0.001 * power.sum())
        self.assertLess(power[band & between].sum(), 0.08 * power[band].sum())

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_clarity_does_not_copy_a_competing_tone_into_a_held_note(self):
        sr = 44100
        t = np.arange(2 * sr) / sr
        note = sum(np.sin(i * 2 * np.pi * 330 * t) / i for i in range(1, 17))
        whistle = np.sin(2 * np.pi * 3135 * t)
        sf.write(self.source, 0.27 * note + 0.045 * whistle, sr)
        result = self.convert(os.environ["LITESVC_NSF"], "--clarity")
        self.assertEqual(result.returncode, 0, result.stderr)
        audio, rate = sf.read(self.out / "converted.wav")
        y = audio[rate // 2 : rate + rate // 2]
        power = abs(np.fft.rfft(y * np.hanning(len(y)))) ** 2
        conflict = power[3085:3185].sum()
        support = power[2920:3020].sum() + power[3250:3350].sum()
        self.assertLess(conflict, 0.12 * support)

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_vibrato_stays_in_time_with_the_source(self):
        from scipy.signal import stft

        t = np.arange(96000) / 24000
        f = 320 + 65 * np.sin(2 * np.pi * 4 * t)
        phase = np.cumsum(f) * 2 * np.pi / 24000
        sf.write(
            self.source,
            0.28 * np.sin(phase) + 0.1 * np.sin(2 * phase) + 0.05 * np.sin(3 * phase),
            24000,
        )
        result = self.convert(os.environ["LITESVC_NSF"])
        self.assertEqual(result.returncode, 0, result.stderr)
        wave, sr = sf.read(self.out / "converted.wav")
        hz, times, spec = stft(wave, sr, nperseg=1764, noverlap=1544, nfft=8192)
        band = (hz > 210) & (hz < 440)
        measured = hz[band][abs(spec[band]).argmax(axis=0)]
        steady = (times > 0.3) & (times < 3.7)
        # Four cycles per second, centred at 320 Hz with a 65 Hz excursion.
        expected = 320 + 65 * np.sin(8 * np.pi * times)
        self.assertLess(np.mean(abs(measured[steady] - expected[steady])), 5)

    @unittest.skipUnless(os.getenv("LITESVC_NSF"), "requires local singing model")
    def test_note_gap_keeps_pitch_driver_continuous_without_filling_the_pause(self):
        t = np.arange(48000) / 24000
        wave = 0.25 * np.sin(2 * np.pi * 220 * t)
        wave[(t > 0.7) & (t < 1.3)] = 0
        sf.write(self.source, wave, 24000)
        result = self.convert(os.environ["LITESVC_NSF"], "--repair-octaves")
        self.assertEqual(result.returncode, 0, result.stderr)
        trace = json.loads((self.out / "pitch.json").read_text())
        self.assertEqual(trace["used"][86], 0)
        self.assertAlmostEqual(trace["driver_hz"][86], 220, delta=10)
        y, sr = sf.read(self.out / "converted.wav")
        self.assertLess(
            y[int(0.9 * sr) : int(1.1 * sr)].std(), y[: sr // 2].std() * 0.02
        )
