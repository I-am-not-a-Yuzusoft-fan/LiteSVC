"""Select the lead trajectory before transposition, once per song."""

import numpy as np
import torch
from scipy.signal import find_peaks, resample_poly, stft
from .pitch import Pitch

HOP = 441
HZ = 10 * np.exp2((1997.3794084376191 + 20 * np.arange(360)) / 1200)


def peaks(row):
    ids = find_peaks(row, distance=5)[0]
    return ids[np.argsort(-row[ids])[:5]]


def support(audio, n):
    """Six harmonics on the RMVPE grid. Chunk the FFT without edge padding seams."""
    orders = np.arange(1, 7)
    bins = np.rint(HZ[:, None] * orders * 8192 / 44100).astype(int)
    padded = np.pad(audio, (3 * HOP, 4 * HOP))
    result = np.empty((n, len(HZ)), np.float32)
    for a in range(0, n, 500):
        stop = min(a + 500, n)
        block = padded[a * HOP : (stop + 5) * HOP]
        z = stft(
            block,
            44100,
            nperseg=6 * HOP,
            noverlap=5 * HOP,
            nfft=8192,
            padded=False,
            boundary=None,
        )[2]
        mag = np.abs(z.T)
        mag /= mag.max(axis=1, keepdims=True) + 1e-8
        evidence = (mag[:, bins] ** 0.65 / np.sqrt(orders)).sum(-1)
        result[a:stop] = evidence / (evidence.max(axis=1, keepdims=True) + 1e-8)
    return result


def path(scores, spectral):
    """Max-sum tracking within one voiced run. Jump cost saturates for real note changes."""
    candidates = []
    back = []
    best = None
    for i, (row, h) in enumerate(zip(scores, spectral, strict=True)):
        cur = np.unique(np.r_[peaks(row), peaks(h), row.argmax()])
        emission = 10 * h[cur] + row[cur]
        if i:
            delta = (candidates[-1][:, None] - cur[None, :]) / 5
            transitions = best[:, None] - np.minimum(delta * delta, 25)
            back.append(transitions.argmax(0))
            emission = emission + transitions.max(0)
        best = emission
        candidates.append(cur)
    states = [best.argmax()]
    for b in reversed(back):
        states.append(b[states[-1]])
    return np.array([c[i] for c, i in zip(candidates, reversed(states))])


def runs(mask):
    bounds = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return bounds.reshape(-1, 2)


def track(scores, audio, *, competitors=False, keep_ridge=False):
    n = len(scores)
    pitch = Pitch.decode(scores, np.arange(n) / 100, 0.03)
    f = pitch["f0"].copy()
    q = pitch["confidence"].copy()
    harmonic = support(audio, n)
    ridge = np.zeros_like(f) if keep_ridge else None
    for a, b in runs(pitch["voiced"]):
        if b - a < 10:
            continue
        h = harmonic[a:b]
        bins = path(scores[a:b], h)
        if ridge is not None:
            ridge[a:b] = HZ[bins]
        # Preserve sub-bin detail of clean notes. A short accidental octave
        # cannot justify moving an entire syllable onto another register.
        jump = np.abs(1200 * np.log2(HZ[bins] / f[a:b]))
        competing = (jump > 120) & (jump < 950)
        for i, j in runs(competing):
            if j - i < 4:
                continue
            positions = np.arange(i, j)
            k = bins[i:j]
            main = scores[a + i : a + j].argmax(1)
            evidence = h[positions, k]
            alt = h[positions, main]
            if evidence.mean() < 0.8 or (evidence - alt).mean() < 0.035:
                continue
            # Quadratic interpolation of spectral peaks avoids 20-cent steps.
            k = k.clip(1, len(HZ) - 2)
            left = h[positions, k - 1]
            right = h[positions, k + 1]
            offset = (
                0.5 * (right - left) / np.maximum(2 * evidence - left - right, 1e-6)
            ).clip(-0.5, 0.5)
            f[a + i : a + j] = HZ[k] * np.exp2(offset / 60)
            q[a + i : a + j] = np.minimum(q[a + i : a + j], 0.35 * evidence)
    result = {"f0": f, "confidence": q}
    if ridge is not None:
        result["ridge"] = ridge
    if competitors:
        result["competing"] = secondary(scores, harmonic, f, q)
    return result


def timeline(dry, tracker, *, competitors=False, keep_ridge=False):
    """Discard duplicated context, then trace through the decoder chunk boundaries."""
    n = len(dry) // HOP
    if len(dry) < 1200:
        return {"f0": np.zeros(n, np.float32), "confidence": np.zeros(n, np.float32)}
    rows = []
    for i in range(0, n, 1000):
        start = max(0, i - 100)
        audio = resample_poly(dry[start * HOP : (i + 1100) * HOP], 160, 441).astype(
            np.float32
        )
        scores = tracker.salience(torch.from_numpy(audio))
        rows.append(scores[i - start : min(n, i + 1000) - start])
    return track(
        np.concatenate(rows), dry, competitors=competitors, keep_ridge=keep_ridge
    )


def secondary(scores, harmonic, f, confidence):
    """Only accept sustained *simultaneous* evidence, never a lone note change."""
    candidates = np.zeros_like(f)
    for i in np.flatnonzero((f > 0) & (confidence >= 0.2)):
        main = np.argmin(abs(HZ - f[i]))
        if harmonic[i, main] < 0.76:
            continue
        for k in peaks(scores[i]):
            # Do not guess at octaves, unisons or a missing lead.
            if (
                9 <= abs(k - main) <= 47
                and scores[i, k] >= 0.055
                and harmonic[i, k] >= 0.48
            ):
                candidates[i] = HZ[k]
                break
    for a, b in runs(candidates > 0):
        if b - a < 6:
            candidates[a:b] = 0
    return candidates


def filter_harmony(audio, track):
    """Attenuate only competing partials away from the selected lead, before shifting."""
    from scipy.signal import istft

    other = track.get("competing")
    if other is None or not np.any(other):
        return audio
    # Overlap-add the removed component, so unaffected samples remain untouched.
    out = audio.copy()
    width = 6 * HOP
    size = 4096
    bins = np.arange(size // 2 + 1) * (44100 / size)
    padded = np.pad(audio, (width // 2, width // 2))
    for start in range(0, len(other), 400):
        stop = min(start + 400, len(other))
        rival = other[start:stop, None]
        if not np.any(rival):
            continue
        lead = track["f0"][start:stop, None]

        def comb(hz, spread):
            k = np.clip(np.rint(bins / np.maximum(hz, 1)), 1, 24)
            return np.exp(-0.5 * ((bins - k * hz) / spread) ** 2)

        # Protect shared harmonics, noise, and consonants.
        strength = (
            track["attenuation"][start:stop, None] if "attenuation" in track else 0.68
        )
        suppress = (
            strength
            * (rival > 0)
            * comb(rival, 22 if "attenuation" in track else 18)
            * (1 - comb(lead, 38))
        )
        suppress[:, bins > 8000] = 0
        a = start * HOP
        block = padded[a : (stop - 1) * HOP + width]
        z = stft(
            block,
            44100,
            nperseg=width,
            noverlap=width - HOP,
            nfft=size,
            boundary=None,
            padded=False,
        )[2]
        # Zero context supplies the same Hann normalization at block boundaries.
        delta = np.pad(z * suppress.T, ((0, 0), (3, 3)))
        removed = istft(delta, 44100, nperseg=width, noverlap=width - HOP, nfft=size)[1]
        left = a - width // 2
        lo, hi = max(0, left), min(len(audio), left + len(removed))
        out[lo:hi] -= removed[lo - left : hi - left]
    return out
