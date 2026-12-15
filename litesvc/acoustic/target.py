"""Role-conditioned Mel calibration and filtering of synthesized audio only."""

import torch
import numpy as np
from scipy.signal import stft, istft
from scipy.ndimage import gaussian_filter, uniform_filter1d


def mix_registers(model, codes, controls, mask, mel, centre, strength):
    """Estimate the speech envelope without transferring its harmonic positions."""
    from .nsf import harmonic_shape

    if not strength:
        return mel
    # Marginalize the decoder's harmonic input over the speech register.
    # Only two distinct templates per pitch are needed (unvoiced and voiced).
    ratios = torch.tensor([0.78, 0.88, 1.0, 1.13, 1.28])
    shapes = harmonic_shape(centre * ratios).to(controls.device)
    voiced = controls[:, 1:2]
    average = torch.zeros_like(mel)
    speech = controls.clone()
    for shape in shapes:
        speech[:, 3:] = shape * voiced
        pred = model.decode(codes[None], speech[None], mask)[0]
        average += pred - 0.72 * speech[:, 3:]
    # Restore the real prior before the usual voiced residual calibration.
    anchored = average / len(shapes) + 0.72 * controls[:, 3:]
    return torch.lerp(mel, anchored, voiced * strength)


def equalize(y, hz, gain):
    """Apply the target's bounded log-amplitude response to the synthesis only."""
    if not any(gain):
        return y
    opts = dict(fs=44100, nperseg=2048, noverlap=1536)
    freqs, _, z = stft(y, **opts)
    response = np.exp(np.interp(freqs, hz, gain, right=0)).astype("float32")
    return istft(z * response[:, None], **opts)[1][: len(y)]


def filter_output(y, f, scale=1.0, tilt=0):
    opts = dict(fs=44100, nperseg=2048, noverlap=1536)
    hz, t, z = stft(y, **opts)
    at = t * 44100 / 512 - 0.5
    pitch = np.interp(at, np.arange(len(f)), f)
    v = uniform_filter1d(np.interp(at, np.arange(len(f)), f > 0), 5)
    freq = hz[:, None]
    ratio = freq / np.maximum(pitch, 1)
    dist = abs(ratio - np.maximum(1, np.rint(ratio)))
    stable = np.clip(1 - abs(np.gradient(pitch)) / 22, 0, 1) * v
    band = np.clip((freq - 550) / 850, 0, 1) * np.clip((7600 - freq) / 2600, 0, 1)
    weight = stable * band * np.clip((pitch - 115) / 115, 0, 1)
    # Preserve frication. Attenuate interharmonic noise only in stable vowels.
    gain = 1 - 0.62 * weight * np.clip((dist - 0.13) / 0.24, 0, 1)
    if scale != 1 or tilt:
        env = 0.5 * np.log(gaussian_filter(abs(z) ** 2, (9, 2.2)) + 1e-10)
        pos = np.minimum(len(hz) - 1, np.arange(len(hz)) / scale)
        a = pos.astype(int)
        diff = (
            env[a] + (pos - a)[:, None] * (env[np.ceil(pos).astype(int)] - env[a]) - env
        )
        delta = diff.clip(-0.8, 0.8) + tilt * np.clip(
            np.log((freq + 300) / 1500), -1, 1
        )
        gain *= np.exp(v * delta * np.clip((8000 - freq) / 1800, 0, 1))
    filtered = istft((z * gain).astype("complex64"), **opts)[1][: len(y)]
    return smooth_sustained_notes(filtered, f)


def smooth_sustained_notes(y, f):
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

    opts = dict(fs=44100, nperseg=2048, noverlap=1536)
    hz, t, z = stft(y, **opts)
    pitch = np.interp(t * 44100 / 512 - 0.5, np.arange(len(f)), f)
    spread = maximum_filter1d(pitch, 17) - minimum_filter1d(pitch, 17)
    stable = np.clip((0.075 * pitch - spread) / (0.04 * pitch + 1), 0, 1) * np.clip(
        (pitch - 230) / 100, 0, 1
    )
    stable = gaussian_filter1d(stable, 3)
    power = abs(z) ** 2
    level = power.sum(0).clip(1e-9)
    profile = 0.5 * np.log(gaussian_filter(power / level, (5, 1.1)) + 1e-9)
    mean = gaussian_filter1d(profile * stable, 9, axis=1) / (
        gaussian_filter1d(stable, 9) + 1e-6
    )
    shaped = z * np.exp((mean - profile).clip(-1.6, 1.6) * stable * 0.94)
    shaped *= np.sqrt(level / (abs(shaped) ** 2).sum(0).clip(1e-9)).clip(0.65, 1.6)
    return istft(shaped.astype("complex64"), **opts)[1][: len(y)]


def settings(voice):
    return {"Sakura": (225, 0.96, -0.08), "Lan": (270, 1.035, 0.04)}.get(
        voice, (260, 1.0, 0.0)
    )


def calibrate(mel, controls, style, rms):
    from scipy.ndimage import gaussian_filter1d

    ctrl = controls.cpu()
    prior = ctrl[:, 3:]
    resid = mel - 0.72 * prior - ctrl[:, 2:3]
    smooth = torch.from_numpy(gaussian_filter1d(resid.numpy(), 1.3, axis=0))
    v = ctrl[:, 1:2]
    mel = mel + v * (0.48 * (smooth - resid).clamp(-0.65, 0.65) + 0.20 * prior)
    ok = (v[:, 0] > 0) & (rms > 0.035)
    if ok.sum() > 25:
        avg = (mel[ok] - ctrl[ok, 2:3] - 0.92 * prior[ok]).mean(0)
        diff = style[1].cpu() - avg
        eq = torch.from_numpy(gaussian_filter1d(diff.numpy(), 3)).clamp(-1.25, 1.25)
        mel += v * eq
    return mel
