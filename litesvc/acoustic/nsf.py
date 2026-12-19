"""Pitch-conditioned singing model. The acoustic targets match OpenVPI PC-NSF 2025.02."""

import math
import time

import numpy as np
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

from . import content, pitch
from .features import verify

RATE = 44100
HOP = 512
VOCODER_SHA = "ba7d43142d41f6900c8264b5662ca7125a50feb8760bb8b9615c61a8f5e6902e"


def check_vocoder(path):
    verify(path, VOCODER_SHA)


def mel_filters():
    return torchaudio.functional.melscale_fbanks(
        1025, 40, 16000, 128, RATE, norm="slaney", mel_scale="slaney"
    )


def grid(y, sr):
    wav = torchaudio.functional.resample(torch.from_numpy(y), sr, RATE)
    n = (len(wav) + HOP - 1) // HOP
    # Frame centres at half a hop, with no synthetic frame after the last sample.
    seconds = (torch.arange(n) + 0.5) * (HOP / RATE)
    frames = F.pad(wav[None], (768, 1280), mode="reflect").unfold(-1, 2048, HOP)[0, :n]
    rms = frames.square().mean(1).clamp_min(1e-10).sqrt()
    return seconds, frames, rms


class Units:
    """Keep two intermediate layers. Resampled views share the original time axis."""

    def __init__(self, weights, device):
        import whisper

        verify(weights, content.DIGEST)
        self.encoder = (
            whisper.load_model(str(weights), device="cpu").encoder.eval().to(device)
        )
        self.device = device
        self.layers = []
        for i in (5, 8):
            self.encoder.blocks[i].register_forward_hook(self.collect)

    def collect(self, module, inputs, output):
        self.layers.append(output[0])

    @torch.no_grad()
    def __call__(self, audio, seconds, rate=16000):
        import whisper

        signal = torchaudio.functional.resample(audio, 16000, rate)
        parts = []
        for chunk in signal.split(480000):
            self.layers.clear()
            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(chunk))
            self.encoder(mel[None].to(self.device))
            valid = (len(chunk) + 319) // 320
            parts.append(
                torch.cat(
                    [F.layer_norm(h[:valid], (768,)) for h in self.layers], -1
                ).cpu()
            )
        h = torch.cat(parts)
        pos = (seconds * rate / 320).clamp_max(len(h) - 1)
        return torch.lerp(h[pos.long()], h[pos.ceil().long()], pos.frac()[:, None])


def harmonic_shape(f0):
    hz = torch.arange(1025) * RATE / 2048
    fundamental = f0[:, None].clamp_min(1)
    distance = hz - (hz / fundamental).round().clamp_min(1) * fundamental
    spectrum = torch.exp(-0.5 * (distance / (21 + hz * 0.008)) ** 2)
    strength = (spectrum @ F.normalize(mel_filters(), p=1, dim=0) + 0.025).log()
    detail = (
        strength
        - F.avg_pool1d(strength[:, None], 11, 1, 5, count_include_pad=False)[:, 0]
    )
    return detail * (f0 > 0)[:, None]


def conditioning(f0, rms):
    log_level = rms.clamp_min(1.0e-5).log()
    voiced = (f0 > 0).float()
    pitch = (f0.clamp_min(60) / 260).log() * voiced
    return torch.cat(
        (torch.stack([pitch, voiced, log_level], 1), harmonic_shape(f0)), 1
    )


class Block(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.conv = nn.Conv1d(width, width, 3, dilation=dilation, padding=dilation)
        self.proj = nn.Sequential(nn.SiLU(), nn.Dropout(0.1), nn.Linear(width, width))

    def forward(self, x, mask):
        h = self.conv((self.norm(x) * mask).transpose(1, 2)).transpose(1, 2)
        return x + self.proj(h)


class Singer(nn.Module):
    def __init__(self, expanded=False):
        super().__init__()
        self.register_buffer("style", torch.zeros(2, 128))
        self.bottleneck = nn.Sequential(
            nn.LayerNorm(1536), nn.Dropout(0.1), nn.Linear(1536, 128), nn.LayerNorm(128)
        )
        self.controls = nn.Sequential(nn.Linear(3, 96), nn.SiLU(), nn.Linear(96, 128))
        self.harmonics = nn.Linear(128, 256, bias=False)
        self.blocks = nn.ModuleList(Block(256, d) for d in (1, 2, 4, 8, 1, 2, 4, 8))
        self.output = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 128))
        if expanded:
            self.range_in = nn.Linear(256, 512)
            self.range_blocks = nn.ModuleList(Block(512, d) for d in (1, 2, 4, 8, 4, 1))
            self.range_out = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, 128))
            nn.init.zeros_(self.range_out[-1].weight)
            nn.init.zeros_(self.range_out[-1].bias)

    @classmethod
    def from_weights(cls, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        model = cls(expanded="range_in.weight" in state)
        model.load_state_dict(state)
        return model

    def encode(self, units):
        return F.normalize(self.bottleneck(units), dim=-1)

    def decode(self, codes, controls, mask):
        pitch, voiced, level = controls[:, :, :3].unbind(-1)
        prior = controls[:, :, 3:]
        h = self.controls(torch.stack((pitch * 3, voiced, (level + 3) * 0.5), -1))
        x = torch.cat((codes * math.sqrt(128), h), -1) + self.harmonics(prior)
        for block in self.blocks:
            x = block(x, mask)
        # Target spectral colour for unvoiced and voiced frames, estimated from training only.
        colour = self.style[voiced.long()]
        mel = colour + level[:, :, None] + 0.72 * prior + 2 * self.output(x)
        if hasattr(self, "range_in"):
            residual = self.range_in(x)
            for block in self.range_blocks:
                residual = block(residual, mask)
            mel = mel + self.range_out(residual)
        return mel


def retrieve(codes, voiced, bank, amount, *, voiced_only=False):
    """Top-8 target neighbours. Smooth the correction and protect consonants."""
    if voiced_only:
        bank = bank[bank[:, -1] > 0]
    keys = F.normalize(bank[:, :-1], dim=1)
    flags = bank[:, -1]
    if len(keys) < 8:
        raise ValueError("Singing dictionary needs at least eight frames")
    retrieved = []
    for q, v in zip(codes.split(256), voiced.split(256)):
        score = q @ keys.T - 0.18 * (v[:, None] - flags).abs()
        similarity, idx = score.topk(8)
        weights = (similarity / 0.035).softmax(1)
        retrieved.append((keys[idx] * weights[:, :, None]).sum(1))
    target = F.normalize(torch.cat(retrieved), dim=1)
    if voiced_only:
        # Smooth neighbours, not the difference to the input. At full strength
        # the voiced code then contains no additive residual of the query.
        active = voiced[:, None]
        smooth = F.avg_pool1d((target * active).T[None], 3, 1, 1)[0].T
        matched = F.normalize(smooth, dim=1)
        return F.normalize(torch.lerp(codes, matched, active * amount), dim=1)
    delta = (target - codes) * voiced[:, None]
    smooth = F.avg_pool1d(delta.T[None], 3, 1, 1, count_include_pad=False)[0].T
    return F.normalize(codes + amount * voiced[:, None] * smooth, dim=1)


def vocode(archive, mel, f0):
    from zipfile import ZipFile

    import onnxruntime as ort

    with ZipFile(archive) as z:
        weights = z.read("pc_nsf_hifigan_44.1k_hop512_128bin_2025.02.onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    session = ort.InferenceSession(weights, options, providers=["CPUExecutionProvider"])
    return session.run(None, {"mel": mel[None].numpy(), "f0": f0[None].numpy()})[0][0]


def refine_mel(mel, frames, f0, sr, natural=False):
    """Guide fine spectral detail without injecting waveform phase."""
    filters = mel_filters()
    hz = filters.argmax(dim=0) * (RATE / 2048)
    spectrum = torch.fft.rfft(frames * torch.hann_window(2048)).abs()
    observed = (spectrum @ filters).clamp_min(1e-5).log()
    # Whisper sees only 16 kHz audio. Supply the missing fricative envelope
    # to the vocoder, leaving low formants and voiced frames alone.
    available = ((0.5 * sr - hz) / 1200).clamp(0, 1)
    high = ((hz - 1800) / 1700).clamp(0, 1) * available
    mix = (f0 == 0).float()[:, None] * high
    # Keep the target's broad spectral envelope. Interpolate only the
    # fine contrast between adjacent harmonics, before waveform generation.
    distance = hz[:, None] - hz[None, :]
    # Smooth in Hz rather than Mel indices. A 110 Hz standard deviation
    # keeps most formant colour in the prediction even on high notes.
    kernel = torch.softmax(-0.5 * (distance / 110) ** 2, dim=-1)

    def envelope(x):
        return 0.5 * ((2 * x).exp() @ kernel).clamp_min(1e-10).log()

    contrast = observed - mel + envelope(mel) - envelope(observed)
    weight = ((hz - 400) / 900).clamp(0, 1) * available
    voiced = (f0 > 0).float()[:, None]
    corrected = mel + voiced * weight * contrast.clamp(-3, 1)
    corrected = torch.lerp(corrected, observed, 0.9 * mix)
    if not natural:
        return corrected

    from scipy.ndimage import gaussian_filter1d

    # Emphasize broad target/source differences, excluding unvoiced sounds.
    kernel = torch.softmax(-0.5 * (distance / (190 + 0.035 * hz)) ** 2, dim=0)
    difference = 0.5 * (
        ((2 * corrected).exp() @ kernel + 1e-10).log()
        - ((2 * observed).exp() @ kernel + 1e-10).log()
    )
    colour = torch.from_numpy(gaussian_filter1d(difference.numpy(), 3, axis=0))
    region = ((7000 - hz) / 2800).clamp(0, 1) * available
    return corrected + voiced * region * 0.36 * colour.clamp(-1.3, 1.3)


def natural_detail(y, x, f0, sr):
    """Use source excitation only above the crossover, shaped by the target."""
    from scipy.ndimage import gaussian_filter, uniform_filter1d
    from scipy.signal import stft, istft

    options = dict(fs=RATE, nperseg=2048, noverlap=1792)
    hz, time, source = stft(x, **options)
    target = stft(y, **options)[2]
    at = time * RATE / HOP - 0.5
    pitch = np.interp(at, np.arange(len(f0)), f0)
    voiced = uniform_filter1d(np.interp(at, np.arange(len(f0)), f0 > 0), 5)
    hz = hz[:, None]

    def envelope(z):
        return np.sqrt(gaussian_filter(abs(z) ** 2, (4, 1.9)) + 1e-11)

    # Keep more transient detail in unvoiced consonants and breath.
    weight = (0.25 + 0.75 * voiced) * np.clip((16000 - hz) / 4500, 0, 1)
    gain = np.clip(envelope(target) / envelope(source), 0.04, 8) ** weight
    ratio = hz / np.maximum(pitch, 1)
    distance = abs(ratio - np.maximum(1, np.rint(ratio)))
    between = np.clip((distance - 0.13) / 0.27, 0, 1)
    guard = voiced * np.clip((pitch - 110) / 120, 0, 1)
    gain *= 1 - 0.52 * between * guard * np.clip((7000 - hz) / 2600, 0, 1)

    cutoff = 1100 + 750 * voiced
    mix = np.clip((hz / cutoff - 0.84) / 0.32, 0, 1)
    if sr < RATE:
        mix *= np.clip((sr / 2 - hz) / 1200, 0, 1)
    angle = mix * (np.pi / 2)
    out = target * np.cos(angle) + source * gain * np.sin(angle)
    return istft(out.astype("complex64"), **options)[1][: len(y)]


def tune_pitch(f0, frames):
    # Estimate F0 with local harmonic peaks, relying on RMVPE for the octave.
    nfft = 4096
    spectrum = torch.fft.rfft(frames * torch.hann_window(2048), nfft).abs()
    partials = torch.arange(1, 7)[None, :]
    exp = f0[:, None] * partials * nfft / RATE
    pos = (exp.round().long()[:, :, None] + torch.arange(-3, 4)).clamp(
        1, spectrum.shape[1] - 2
    )
    row = torch.arange(len(f0))[:, None, None]
    mag = spectrum[row, pos]
    peak = mag.argmax(-1, keepdim=True)
    idx = pos.gather(-1, peak)
    x, y, z = (
        spectrum[row, idx - 1].clamp_min(1e-5).log(),
        spectrum[row, idx].clamp_min(1e-5).log(),
        spectrum[row, idx + 1].clamp_min(1e-5).log(),
    )
    offset = (0.5 * (x - z) / (x + z - 2 * y).clamp_max(-0.001)).clamp(-0.5, 0.5)
    estimate = (idx + offset).squeeze(-1) * RATE / nfft / partials
    w = mag.amax(-1) * ((peak.squeeze(-1) > 0) & (peak.squeeze(-1) < 6))
    w *= (estimate - f0[:, None]).abs() < 0.045 * f0[:, None]
    est = (w * estimate).sum(1) / w.sum(1).clamp_min(0.0001)
    # no pitch smoothing across articulations
    return torch.where((est - f0).abs() < 0.04 * f0, 0.8 * est + 0.2 * f0, f0)


def protect_low_notes(y, x, f0):
    """Rebalance weak bass fundamentals, using only the target's phase."""
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import stft, istft

    options = dict(fs=RATE, nperseg=2048, noverlap=1536)
    hz, times, target = stft(y, **options)
    f = np.interp(times * RATE / HOP - 0.5, np.arange(len(f0)), f0)
    support = np.clip((285 - f) / 60, 0, 1) * np.clip((f - 85) / 60, 0, 1)
    if not support.any():
        return y
    # Measure a band around F0 with a short temporal average. Leave a
    # missing/unsupported fundamental alone rather than injecting source audio.
    distance = abs(hz[:18, None] - f)
    band = np.clip((72 - distance) / 36, 0, 1)

    def fraction(z):
        power = abs(z) ** 2
        energy = gaussian_filter1d(power.sum(0), 2)
        first = gaussian_filter1d((power[:18] * band).sum(0), 2)
        return first / (energy + 1e-9)

    expected = np.minimum(0.32, 0.52 * fraction(stft(x, **options)[2]))
    observed = fraction(target)
    gain = np.sqrt(expected / (observed + 1e-4)).clip(1, 8)
    boost = gaussian_filter1d(support * (gain - 1), 1.5)
    target[:18] *= 1 + band * boost
    return istft(target, **options)[1][: len(y)]


@torch.inference_mode()
def synthesize(
    wav,
    sr,
    bundle,
    device,
    amount,
    repair,
    clarity=False,
    natural=False,
    target_voice=None,
    timbre=None,
    denoiser=None,
    diffusion_steps=8,
    diffusion_strength=0.65,
    style=None,
    semitones=0,
    shared_models=None,
    shared_vocoder=None,
):
    from .singing import repair_octaves

    torch.set_num_threads(3)
    seconds, frames, rms = grid(wav, sr)
    audio = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    shared_models = shared_models or bundle
    verify(shared_models / "rmvpe.onnx", pitch.DIGEST)
    raw = pitch.Pitch(shared_models / "rmvpe.onnx")(
        audio, seconds.numpy(), threshold=0.03
    )["f0"]
    f0 = torch.from_numpy(repair_octaves(raw) if repair else raw)
    octave_frames = int(np.count_nonzero(raw != f0.numpy()))
    if natural or target_voice:
        f0 = tune_pitch(f0, frames)
    if semitones:
        if not target_voice or natural or not -12 <= semitones <= 12:
            raise ValueError(
                "Transposition requires target-only mode within one octave"
            )
        f0 = f0 * (2 ** (semitones / 12))
    start = time.perf_counter()
    units = Units(shared_models / "small.pt", device)(audio, seconds)
    model = Singer.from_weights(bundle / "best.pt")
    model.eval().to(device)
    codes = model.encode(units.to(device))
    if style is not None:
        if not target_voice:
            raise ValueError("A style requires a target voice")
        f0, rms, env, accent = style.apply(f0, rms, codes)
    controls = conditioning(f0, rms).to(device)
    pitch_controls = controls.clone() if denoiser is not None else None
    count = 0
    if amount:
        bank = (
            torch.load(bundle / "bank.pt", weights_only=True, map_location="cpu")
            .float()
            .to(device)
        )
        count = len(bank)
        z = codes
        codes = retrieve(
            z, controls[:, 1], bank, amount, voiced_only=bool(timbre or style)
        )
        if style is not None:
            codes = style.retrieve(codes, z, controls[:, 1], amount)
    mask = torch.ones(1, len(codes), 1, device=device)
    if target_voice:
        from . import target

        centre, scale, tilt = target.settings(target_voice)
        if timbre and timbre["neutral_formants"]:
            scale, tilt = 1.0, 0.0
        if style is not None:
            centre, scale, tilt = style.center, 1.0, 0.0
            controls[:, 0] = (
                0.75 * controls[:, 0] + 0.25 * math.log(centre / 260) * controls[:, 1]
            )
        else:
            controls[:, 0] = (
                0.32 * controls[:, 0] + 0.68 * math.log(centre / 260) * controls[:, 1]
            )
    mel = model.decode(codes[None], controls[None], mask)[0]
    if style is not None:
        mel = target.mix_registers(model, codes, controls, mask, mel, centre, 0.12)
    if timbre:
        mel = target.mix_registers(
            model, codes, controls, mask, mel, centre, timbre["register_mix"]
        )
    if denoiser is not None:
        from .diffusion import refine

        mel = refine(
            denoiser,
            mel,
            pitch_controls,
            codes,
            steps=diffusion_steps,
            strength=diffusion_strength,
        )
    mel = mel.cpu()
    if target_voice:
        mel = target.calibrate(mel, controls, model.style, rms)
        if style is not None:
            mel += env
    if clarity or natural:
        mel = refine_mel(mel, frames, f0, sr, natural)
    elapsed = time.perf_counter() - start
    # The oscillator takes control points at hop boundaries, not Mel frame centres.
    # Bridge gaps only in the driver. Voicing and energy still condition the decoder.
    valid = np.flatnonzero(f0.numpy() > 0)
    drive = f0
    if len(valid):
        contour = np.interp(np.arange(len(f0)) - 0.5, valid, np.log(f0.numpy()[valid]))
        drive = torch.from_numpy(np.exp(contour).astype("float32"))
    signal = vocode(
        shared_vocoder or bundle / "vocoder.oudep", mel.clamp(-11.51, 3), drive
    )
    n = round(len(wav) * RATE / sr)
    if (
        abs(len(signal) - n) > HOP
        or not np.isfinite(signal).all()
        or signal.std() < 1.0e-5
    ):
        raise ValueError("Invalid PC-NSF reconstruction")
    y = np.pad(signal[:n], (0, max(0, n - len(signal))))
    if target_voice:
        from scipy.ndimage import uniform_filter1d

        y = target.filter_output(y, f0.numpy(), scale, tilt)
        if timbre:
            y = target.equalize(y, timbre["hz"], timbre["gain"])

        def level(signal):
            return np.sqrt(
                uniform_filter1d(signal.astype(float) ** 2, RATE // 10).clip(0)
            )

        source = torchaudio.functional.resample(torch.from_numpy(wav), sr, RATE)
        envelope = level(source.numpy()[:n])
        if style is not None:
            envelope *= np.exp(np.interp(np.arange(n), seconds.numpy() * RATE, accent))
        ratio = np.clip(envelope / (level(y) + 0.0015), 0, 3.5)
        if style is not None:
            ratio *= np.clip(ratio.clip(0.001) ** (-0.15), 0.7, 1.4)
        if timbre and timbre["dynamics"]:
            # Retain some decoder dynamics without raising silence or losing
            # weak syllables. Limit deviation from the original envelope.
            ratio *= np.clip(ratio.clip(0.001) ** -timbre["dynamics"], 0.67, 1.55)
        y *= ratio
    if natural:
        original = torchaudio.functional.resample(torch.from_numpy(wav), sr, RATE)
        y = natural_detail(y, original.numpy()[:n], f0.numpy(), sr)
        y = protect_low_notes(y, original.numpy()[:n], f0.numpy())
    y /= max(1, abs(y).max() / 0.97)
    return (
        y,
        dict(
            model="nsf-v1",
            natural=natural,
            target_only=bool(target_voice),
            octave_frames=octave_frames,
            clarity=clarity or natural,
            retrieval=amount,
            dictionary_frames=count,
            excitation=natural,
            sample_rate=RATE,
            acoustic_seconds=elapsed,
            vocoder="PC-NSF-HiFiGAN 2025.02",
            peak_cuda_bytes=torch.cuda.max_memory_allocated()
            if device == "cuda"
            else 0,
        ),
        dict(
            hop_seconds=HOP / RATE,
            offset_seconds=0.5 * HOP / RATE,
            raw=raw.tolist(),
            used=f0.tolist(),
            driver_hz=drive.tolist(),
            driver_offset_seconds=0,
        ),
    )
