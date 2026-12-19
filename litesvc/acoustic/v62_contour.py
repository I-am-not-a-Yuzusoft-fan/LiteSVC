"""Local V6.2 melody repairs on 10 ms frames. All distances are in semitones."""

import numpy as np
from scipy.ndimage import gaussian_filter1d

from .v6_pitch import HOP, runs


def _steps(notes, voiced):
    return np.flatnonzero(voiced[1:] & voiced[:-1] & (abs(np.diff(notes)) >= 1.8)) + 1


def _excursions(notes, voiced, limit):
    """Pair an abrupt departure and return inside one uninterrupted phrase."""
    for start, stop in runs(voiced):
        edges = _steps(notes[start:stop], voiced[start:stop]) + start
        for a, b in zip(edges, edges[1:]):
            if b - a > limit or a - start < 3 or stop - b < 3:
                continue
            left, right = notes[a - 1], notes[b]
            if (
                abs(left - right) > 2.5
                or (notes[a] - left) * (notes[b - 1] - right) <= 0
            ):
                continue
            if max(np.ptp(notes[a - 3 : a]), np.ptp(notes[b : b + 3])) > 1.5:
                continue
            yield a, b


def _bridge(left, right, n):
    u = np.arange(1, n + 1) / (n + 1)
    return left + (right - left) * u**2 * (3 - 2 * u)


def _fundamental(audio, a, b, expected):
    """Check the actual fundamental. Harmonic sums alone can invent suboctaves."""
    size = 8192
    block = audio[(a - 3) * HOP : (b + 2) * HOP]
    frames = np.lib.stride_tricks.sliding_window_view(block, 6 * HOP)[::HOP]
    mag = abs(np.fft.rfft(frames * np.hanning(6 * HOP), size))
    bins = np.arange(1, size // 2) * (44100 / size)
    near = abs(12 * np.log2(bins) - expected[:, None]) < 1.5
    peaks = (mag[:, 1:-1] > mag[:, :-2]) & (mag[:, 1:-1] >= mag[:, 2:])
    i = np.arange(b - a)
    k = (mag[:, 1:-1] * near * peaks).argmax(1) + 1
    center = mag[i, k]
    strong = near[i, k - 1] & peaks[i, k - 1] & (center > 0.16 * mag.max(1).clip(1e-6))
    if strong.mean() < 0.65:
        return None
    left, right = mag[i, k - 1], mag[i, k + 1]
    delta = (0.5 * (right - left) / (2 * center - left - right).clip(1e-9)).clip(
        -0.5, 0.5
    )
    freq = (k[strong] + delta[strong]) * (44100 / size)
    return np.interp(i, i[strong], 12 * np.log2(freq))


def recover(f, confidence, ridge, audio, hum):
    """Revisit short wrong-voice locks, including octave-sized ones, before masking."""
    out = f.copy()
    notes = 12 * np.log2(f.clip(1).astype(float))
    path = 12 * np.log2(ridge.clip(1))
    voiced = (f > 0) & (hum < 0.05)
    for a, b in _excursions(notes, voiced, 32):
        bridge = _bridge(notes[a - 1], notes[b], b - a)
        distance = notes[a:b] - bridge
        # A higher alternative may just be the second partial of a real low note.
        # At a strong octave, insist on independent trajectory and spectral support.
        agrees = np.mean(abs(path[a:b] - bridge) < 1.6) >= 0.75
        weak = np.median(confidence[a:b]) < 0.26
        if not agrees and not weak:
            continue
        if np.median(distance) < 0 and (not weak or not agrees):
            continue
        peak = _fundamental(audio, a, b, bridge)
        if peak is None or np.any(abs(np.diff(peak)) > 1.5):
            continue
        curve = gaussian_filter1d(
            np.r_[notes[a - 1], peak, notes[b]], 1.2, mode="nearest"
        )
        out[a:b] = np.exp2(curve[1:-1] / 12)
    # A one-frame tracker lock at a syllable boundary has only one anchor.
    # Require the six-harmonic path to agree with it. Never extend voicing.
    for start, stop in runs(voiced):
        if stop - start < 5:
            continue
        for i, j in ((start, start + 1), (stop - 1, stop - 2)):
            if (
                confidence[i] < 0.30
                and notes[i] - notes[j] > 7
                and abs(path[i] - notes[j]) < 0.85
            ):
                out[i] = f[j]
    return out


def smooth(f, confidence, hum=None):
    """Last check after transposition and sustain. Preserve rests and trusted notes."""
    out = f.copy()
    voiced = f > 0
    if hum is not None:
        voiced &= hum < 0.05
    notes = 12 * np.log2(f.clip(1).astype(float))
    for a, b in _excursions(notes, voiced, 15):
        if np.median(confidence[a:b]) > 0.24 or confidence[a:b].max() > 0.5:
            continue
        if min(confidence[a - 1], confidence[b]) < 0.3:
            continue
        notes[a:b] = _bridge(notes[a - 1], notes[b], b - a)
        out[a:b] = np.exp2(notes[a:b] / 12)
    # For uncertain switches without a return, ease only the immediate edge.
    # Never turn a large register change into a long artificial glissando.
    for i in _steps(notes, voiced):
        if i < 3 or i + 3 > len(f) or not voiced[i - 3 : i + 3].all():
            continue
        if max(confidence[i - 1 : i + 1]) > 0.4 or abs(notes[i] - notes[i - 1]) > 5:
            continue
        if max(np.ptp(notes[i - 3 : i]), np.ptp(notes[i : i + 3])) > 1.2:
            continue
        out[i - 2 : i + 2] = np.exp2(_bridge(notes[i - 3], notes[i + 2], 4) / 12)
    return out
