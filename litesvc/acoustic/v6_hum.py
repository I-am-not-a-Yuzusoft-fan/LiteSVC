"""Wordless singing detection and character-local sustained units at 100 Hz."""

import numpy as np
import torch
from scipy.ndimage import (
    uniform_filter1d,
    maximum_filter1d,
    median_filter,
    gaussian_filter1d,
)
from scipy.signal import resample_poly
from .features import verify
from .v6_pitch import runs
from .v6_lyrics import VOCAB, segment_logits

SHA = "844ee869ca5426d12c6aa1876280c40099487bda74827da1ccbeeaffbe7143dd"


def events(audio, models):
    import onnxruntime as ort

    path = models / "yamnet.onnx"
    verify(path, SHA)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 3
    session = ort.InferenceSession(
        str(path), options, providers=["CPUExecutionProvider"]
    )
    rows = []
    # 50 windows per block, with lookahead for the final window.
    for i in range(0, len(audio), 24 * 44100):
        y = resample_poly(audio[i : i + 25 * 44100], 160, 441).astype(np.float32)
        if len(y) < 15600:
            y = np.pad(y, (0, 15600 - len(y)))
        scores = session.run(None, {session.get_inputs()[0].name: y})[0]
        # AudioSet Humming, Singing, Choir, Music, Speech, Silence.
        rows.append(scores[:50, [32, 24, 25, 132, 0, 494]])
    return np.concatenate(rows)


def wordless(rows, track):
    """Require a sustained melodic phrase for indirect evidence, never CTC blanks alone."""
    hum, singing, choir, music, speech, silence = rows.T
    f = track["f0"]
    voiced = (f > 0) & (track["confidence"] > 0.05)
    # Ignore pitch outliers and an isolated held vowel. Count distinct stable notes.
    melodic = np.zeros(len(rows))
    for i in range(len(rows)):
        t = 48 * (i + 1)
        sl = slice(max(0, t - 175), min(len(f), t + 175))
        valid = voiced[sl]
        if not len(valid) or valid.mean() < 0.55:
            continue
        notes = 12 * np.log2(f[sl][valid])
        lo, hi = np.percentile(median_filter(notes, 9), [15, 85])
        if 2 < hi - lo < 19:
            melodic[i] = 1
    music_context = uniform_filter1d(np.maximum(music, choir), 5)
    indirect = (
        melodic
        * (music_context > 0.4)
        * (1 - speech)
        * (1 - silence)
        * np.maximum.reduce([choir, music, 0.6 * singing])
    )
    return np.maximum(hum, indirect * 0.65)


def regions(track, scores, blocked):
    f = track["f0"]
    n = len(f)
    # Strong windows seed a phrase. Bridge brief classifier dropouts only
    # when there is a continuing melody and no lyric evidence.
    strength = np.interp(np.arange(n), 48 * (np.arange(len(scores)) + 1), scores)
    voiced = (f > 0) & (track["confidence"] > 0.05)
    active = uniform_filter1d(voiced.astype(float), 81) > 0.42
    seed = (strength > 0.19) & active & ~blocked
    result = np.zeros(n, np.float32)
    for a, b in runs(active & ~blocked & (maximum_filter1d(seed, 301))):
        if seed[a:b].sum() < 75:
            continue
        left, right = np.flatnonzero(seed[a:b])[[0, -1]] + a
        lo = max(a, left - 145)
        hi = min(b, right + 66)
        result[lo:hi] = 1
    return gaussian_filter1d(result, 5) * (f > 0) * ~blocked


def protect_words(ids, n):
    """Consonants and changes of vowel count as evidence, including nasal onsets."""
    out = np.zeros(n, bool)
    tokens = np.flatnonzero((ids >= 4) & (ids < 46) & (ids != np.r_[-1, ids[:-1]]))
    for i, t in enumerate(tokens):
        if 11 <= ids[t] < 46 and ids[t] not in (17, 21, 28):
            out[t] = True
        if i and t - tokens[i - 1] < 35 and ids[t] != ids[tokens[i - 1]]:
            out[tokens[i - 1] : t + 1] = True
    return out


def detect(dry, models, track, guide):
    n = len(track["f0"])
    if n < 100:
        return np.zeros(n, np.float32)
    rows = events(dry, models)
    scores = wordless(rows, track)
    blocked = np.zeros(n, bool)
    if guide is not None:
        g = guide.cpu().numpy()[:n]
        blocked[: len(g)] = g[:, 1] > 0.25
    mask = regions(track, scores, blocked)
    # Check the original and a lower register for phones missed at singing pitch.
    # Only the recognizer sees resampled audio. Map evidence back to the same clock.
    for a, b in runs(maximum_filter1d(mask > 0.1, 401)):
        audio = dry[a * 441 : b * 441]
        for up, down in ((1, 1), (5, 4)):
            ids = segment_logits(
                resample_poly(audio, up, down), models / "ja/model_q4.onnx"
            ).argmax(-1)
            hits = np.flatnonzero(protect_words(ids, len(ids)))
            blocked[
                np.minimum(a + np.rint(hits * 2 * down / up).astype(int), n - 1)
            ] = True
    mask = regions(track, scores, maximum_filter1d(blocked, 91))
    # Music alone also covers pitched words. Require three independent YAMNet
    # windows without lyrics unless there is explicit humming/choir evidence.
    direct = np.maximum(rows[:, 0], rows[:, 2])
    centres = 48 * (np.arange(len(rows)) + 1)
    for a, b in runs(maximum_filter1d(mask > 0.1, 41)):
        inside = (centres >= a) & (centres < b)
        if b - a < 3 * 96 and not np.any(direct[inside] > 0.19):
            mask[a:b] = 0
    print(
        "V6 哼唱候选（秒）",
        [
            (int(a) / 100, int(b) / 100)
            for a, b in runs(maximum_filter1d(mask > 0.5, 31))
        ],
        flush=True,
    )
    return mask


def prototype(training):
    # Training rows contain clean target ContentVec and 100 Hz phone guides.
    for symbol in ("N", "u"):
        parts = []
        for _, _, _, f, _, clean, g, _ in training:
            keep = (
                (g[:, 0] == VOCAB[symbol])
                & (g[:, 1] > 0.10)
                & (g[:, 2] < 0.25)
                & (f > 0)
            )
            for a, b in runs(keep.numpy()):
                if b - a >= 7:
                    parts.append(clean[a + 2 : b - 2].float().mean(0))
        if len(parts) >= 4:
            x = torch.stack(parts)
            sim = torch.nn.functional.cosine_similarity(x, x.mean(0))
            return x[sim >= sim.median()].mean(0)
    return None


def trace(dry, track, mask):
    """Follow one spectral ridge across overlapping sustained vowels."""
    from scipy.signal import stft
    from .v6_pitch import HZ

    f = track["f0"]
    # Allow short tracking gaps only if a tonal peak continues through them.
    active = maximum_filter1d(mask > 0.5, 25)
    for a, b in runs(active):
        if b - a < 40:
            continue
        # Keep FFT memory bounded on long wordless passages.
        spectra = []
        for i in range(a, b, 250):
            j = min(i + 250, b)
            lo, hi = i * 441 - 1764, (j - 1) * 441 + 1764
            audio = np.pad(dry[max(0, lo) : hi], (max(0, -lo), max(0, hi - len(dry))))
            bins, _, z = stft(
                audio,
                44100,
                nperseg=3528,
                noverlap=3087,
                nfft=8192,
                padded=False,
                boundary=None,
            )
            spectra.append(np.array([np.interp(HZ, bins, abs(row)) for row in z.T]))
        mag = np.concatenate(spectra)
        peak = mag.max(1)
        rel = mag / np.maximum(peak[:, None], 1e-6)
        prior = f[a:b]
        # Multiple simultaneous pitches are possible. Reward a persistent
        # spectral peak near the local register, not a framewise winner.
        centre = median_filter(np.maximum(prior, 1), size=75, mode="nearest")
        distance = abs(np.log2(HZ / np.maximum(prior[:, None], 1)))
        score = rel**0.6 + 0.23 * np.exp(-0.5 * (distance / 0.045) ** 2)
        score -= 0.33 * np.minimum(abs(np.log2(HZ / centre[:, None])), 1)
        choices = np.argsort(-score, axis=1)[:, :36]
        rows = np.take_along_axis(score, choices, axis=1)
        total = rows[0]
        prev = []
        for k in range(1, len(rows)):
            delta = abs(choices[k - 1, :, None] - choices[k, None, :])
            cost = np.minimum(
                0.025 * delta + 0.075 * np.maximum(delta - 1, 0) ** 2, 6.0
            )
            table = total[:, None] - cost
            prev.append(table.argmax(0))
            total = rows[k] + table.max(0)
        path = [total.argmax()]
        for parent in reversed(prev):
            path.append(parent[path[-1]])
        idx = choices[np.arange(len(rows)), path[::-1]]

        # Interpolate in log-frequency to retain small vibrato.
        def sample(offset):
            return mag[np.arange(len(rows)), (idx + offset).clip(0, len(HZ) - 1)]

        left, c, right = sample(-1), sample(0), sample(1)
        offset = (0.5 * (right - left) / np.maximum(2 * c - left - right, 1e-7)).clip(
            -0.5, 0.5
        )
        hz = HZ[idx] * np.exp2(offset / 60)
        keep = mask[a:b] > 0.5
        for i, j in runs(~keep):
            if (
                i > 0
                and j < len(keep)
                and j - i < 24
                and not prior[i:j].any()
                and np.all(c[i:j] > max(0.0005, 0.04 * np.median(peak)))
            ):
                keep[i:j] = True
                mask[a + i : a + j] = 1
                track["confidence"][a + i : a + j] = 0.2
        f[a:b][keep] = hz[keep]
    track["f0"] = melody(f, mask)


def melody(f, mask):
    out = f.copy()
    for a, b in runs((mask > 0.5) & (f > 0)):
        if b - a < 12:
            continue
        log = np.log2(f[a:b])
        trend = median_filter(log, size=15, mode="nearest")
        # Reject isolated jumps without snapping vibrato to a note grid.
        out[a:b] = np.exp2(
            gaussian_filter1d(np.where(abs(log - trend) > 0.12, trend, log), 1.2)
        )
    return out


def resonance(audio, mask):
    """Soften upper partials in sustained nasal vowels only, after role EQ."""
    from scipy.signal import butter, sosfiltfilt

    filt = butter(3, 1050, fs=44100, output="sos")
    out = audio.copy()
    for a, b in runs(maximum_filter1d(mask > 0.01, 31)):
        start, stop = a * 441, b * 441
        x = audio[start:stop]
        y = sosfiltfilt(filt, x)

        def energy(z):
            return uniform_filter1d(z.astype(float) ** 2, 4410).clip(0)

        level = np.sqrt(energy(x) / (energy(y) + 1e-8)).clip(1, 3)
        gain = np.interp(
            np.arange(len(x)) / 441, np.arange(b - a), gaussian_filter1d(mask[a:b], 2)
        )
        out[start:stop] = x + 0.9 * gain * (y * level - x)
    return out.clip(-0.99, 0.99)


def sustain(units, weight, anchor):
    if anchor is None:
        # Legacy roles lack labeled nasal exemplars. Pool the current
        # singer's own decoder units within the detected voiced phrase.
        y = units.clone()
        for a, b in runs((weight > 0.1).cpu().numpy()):
            y[:, a:b] = units[:, a:b].mean(1, keepdim=True)
    else:
        y = anchor.to(units).view(1, 1, -1)
    return torch.lerp(units, y, weight[None, :, None] * 0.92)
