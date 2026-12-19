"""Role-specific spectral calibration and front vowel protection at 44.1 kHz."""

import numpy as np
from scipy.signal import butter, sosfiltfilt, firwin2, oaconvolve, welch
from scipy.ndimage import uniform_filter1d


def balance(y, x):
    """Gate synthesized high frequencies using only source sibilance timing."""

    def high(w, hz):
        return sosfiltfilt(
            butter(2, hz, fs=44100, btype="highpass", output="sos"), w
        ).astype(np.float32)

    def rms(w):
        return np.sqrt(uniform_filter1d(w**2, 882).clip(0))

    def gate(w):
        return rms(high(w, 3900)) / (rms(w) + 0.001)

    ratio = gate(x)
    hiss = uniform_filter1d(((ratio - 0.23) * 2.4).clip(0, 1), 661)
    offset = high(y, 1550) * (-0.32 + 0.86 * hiss)
    out = y + offset
    return out / max(1, abs(out).max() / 0.97)


def stabilize(y, x):
    """Protect a low F1/high F2 vowel when synthesis loses its upper resonance."""

    def band(w, a, b):
        return sosfiltfilt(
            butter(3, [a, b], fs=44100, btype="bandpass", output="sos"), w
        ).astype(np.float32)

    def level(w):
        return np.sqrt(uniform_filter1d(w**2, 2205).clip(0))

    def front(w):
        low = level(band(w, 170, 510))
        mid = level(band(w, 900, 2200))
        high = level(band(w, 2650, 4600))
        return (low / (mid + 0.0003)), high / (mid + 0.0003)

    lo, hi = front(x)
    _, generated = front(y)
    mask = (
        np.clip((lo - 3) / 4, 0, 1)
        * np.clip((hi - 0.55) / 0.6, 0, 1)
        * np.clip((1.15 - generated) / 0.65, 0, 1)
    )
    mask = uniform_filter1d(uniform_filter1d(mask, 2205), 2205)
    v = y + mask * (3.8 * band(y, 2550, 4600) - 0.85 * band(y, 610, 2000))
    return v / max(1, abs(v).max() / 0.97)


def spectrum(x):
    hz, p = welch(x, 44100, nperseg=2048)
    bins = np.array(
        [
            0,
            450,
            700,
            950,
            1250,
            1600,
            2000,
            2500,
            3100,
            3800,
            4600,
            5600,
            6800,
            8200,
            10000,
            14000,
            22050,
        ]
    )
    q = np.array([np.mean(p[(hz > a) & (hz < b)]) for a, b in zip(bins, bins[1:])])
    return 10 * np.log10(q + 1e-12), (bins[:-1] + bins[1:]) / 2


def tune(y, reference, factor):
    a, h = spectrum(y)
    b = np.asarray(reference, dtype=a.dtype)
    gain = b - a
    gain -= np.median(gain[2:-3])
    gain[:1] = 0
    gain[-2:] = 0

    filt = firwin2(
        513,
        np.r_[0, h, 22050],
        10 ** (np.r_[0, gain, 0].clip(-7, 7) * factor / 20),
        fs=44100,
    )
    out = oaconvolve(y, filt, mode="same")
    return out / max(1, abs(out).max() / 0.97)


def calibration(folder):
    import torch

    waves = []
    total = 0
    for path in sorted(folder.glob("*.pt")):
        row = torch.load(path, weights_only=True, map_location="cpu")
        if row["split"] == "train":
            waves.append(row["audio"].numpy())
            total += len(waves[-1])
            if total >= 900 * 44100:
                break
    return spectrum(np.concatenate(waves))[0].tolist()


def apply(y, x, reference, shift=0):
    if len(y) < 2048:
        return y
    if len(reference) != 16 or not np.isfinite(reference).all():
        raise ValueError("Invalid role spectrum")
    calibrated = tune(balance(y, x), reference, 0.65).astype(np.float32)
    if not shift:
        calibrated = stabilize(calibrated, x)
    return calibrated
