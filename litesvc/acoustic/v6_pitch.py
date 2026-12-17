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


def track(scores, audio):
    n = len(scores)
    pitch = Pitch.decode(scores, np.arange(n) / 100, 0.03)
    f = pitch["f0"].copy()
    q = pitch["confidence"].copy()
    harmonic = support(audio, n)
    for a, b in runs(pitch["voiced"]):
        if b - a < 10:
            continue
        h = harmonic[a:b]
        bins = path(scores[a:b], h)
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
    return {"f0": f, "confidence": q}


def timeline(dry, tracker):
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
    return track(np.concatenate(rows), dry)
