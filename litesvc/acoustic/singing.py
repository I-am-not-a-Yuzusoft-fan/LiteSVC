import numpy as np


def focus_lead(audio, sr):
    """Attenuate time-frequency bins with strong stereo differences."""
    from scipy.signal import stft, istft
    from scipy.ndimage import gaussian_filter

    mid = audio.mean(1)
    side = (audio[:, 0] - audio[:, 1]) / 2
    size = min(len(mid), round(sr * 0.093))
    options = dict(fs=sr, nperseg=size, noverlap=size - size // 8)

    def power(z):
        return gaussian_filter(abs(z) ** 2, (1, 2))

    m = stft(mid, **options)[2]
    mm = power(m)
    ss = power(stft(side, **options)[2])
    mask = np.clip(mm / (mm + 6 * ss + 1e-12), 0.07, 1)
    lead = istft(m * mask, **options)[1][: len(mid)]
    return lead * min(2, mid.std() / max(lead.std(), 1e-8))


def restore_lead(lead, vocals, sr):
    """Recover centre dropouts before encoding, leaving wide backing parts out."""
    from scipy.ndimage import uniform_filter1d

    def average(x):
        return uniform_filter1d(x, max(1, round(0.08 * sr)))

    def level(x):
        return np.sqrt(np.maximum(average(x * x), 0))

    mid = vocals.mean(1)
    strength = level(mid) + 1e-5
    side = vocals[:, 0] - mid
    width = level(side) / strength
    central = np.clip((0.6 - width) / 0.35, 0, 1)
    # Short coincidences between two wide voices can look temporarily central.
    window = max(1, round(0.36 * sr))
    wide = uniform_filter1d(side**2, window)
    centre = uniform_filter1d(mid**2, window)
    central *= np.clip((0.44 - wide / (centre + 1e-9)) / 0.2, 0, 1)
    missing = np.clip((0.85 - level(lead) / strength) / 0.45, 0, 1)
    return lead + average(central * missing) * (mid - lead)


def repair_octaves(raw):
    """Fold brief octave excursions back only between stable voiced anchors."""
    used = raw.copy()
    for start in range(2, len(raw) - 2):
        anchor = raw[start - 1]
        if anchor <= 0 or abs(raw[start - 2] - anchor) > 0.07 * anchor:
            continue
        for end in range(start + 1, min(start + 7, len(raw) - 1)):
            if np.any(abs(raw[end : end + 2] - anchor) > 0.14 * anchor):
                continue
            segment = raw[start:end]
            factor = 2 if segment[0] < anchor else 0.5
            expected = np.linspace(anchor, raw[end], end - start + 2)[1:-1]
            if np.all(abs(segment * factor - expected) < 0.12 * expected):
                used[start:end] = segment * factor
            break
    return used


def steady_notes(f0, repair=True):
    """Attenuate repeated pitch swings on voiced runs sampled every 10 ms."""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d, minimum_filter1d

    result = f0.copy()
    hold = np.zeros_like(f0)
    if len(f0) < 9:
        return result, hold

    # A tracker may briefly lock onto another partial before a consonant.
    # Require compatible anchors on both sides and never fill an unvoiced gap.
    if repair:
        for i in (
            np.flatnonzero(
                (f0[1:] > 0) & (f0[:-1] > 0) & (abs(f0[1:] - f0[:-1]) > 0.15 * f0[:-1])
            )
            + 1
        ):
            if i < 3 or i + 3 >= len(f0):
                continue
            anchor = f0[i - 1]
            if np.max(abs(f0[i - 3 : i] - anchor)) > 0.05 * anchor:
                continue
            for j in range(i + 1, min(i + 9, len(f0) - 2)):
                if np.max(abs(f0[j : j + 3] - anchor)) > 0.05 * anchor:
                    continue
                section = f0[i:j]
                voiced = section > 0
                if np.count_nonzero(~voiced) <= 2 and np.all(
                    abs(section[voiced] - anchor) > 0.13 * anchor
                ):
                    bridge = np.linspace(anchor, f0[j], j - i + 2)[1:-1]
                    result[i:j] = np.where(voiced, bridge, 0)
                break

    # Separate note jumps before smoothing. Work in cents, independent of key.
    cents = 1200 * np.log2(np.maximum(result, 1).astype(np.float64))
    changes = (
        np.flatnonzero(
            (abs(np.diff(cents)) > 165) | ((result[1:] > 0) != (result[:-1] > 0))
        )
        + 1
    )
    edges = np.r_[0, changes, len(result)]
    for a, b in zip(edges, edges[1:]):
        if b - a < 22 or result[a] <= 0:
            continue
        x = cents[a:b]
        # Total motion minus net motion is zero on a monotonic slide.
        padded = np.pad(x, 12, mode="edge")
        travel = np.convolve(abs(np.diff(padded)), np.ones(24), mode="valid")
        reversal = np.maximum(0, travel - abs(padded[24:] - padded[:-24]))
        trend = gaussian_filter1d(x, 5, mode="nearest")
        span = maximum_filter1d(trend, 13) - minimum_filter1d(trend, 13)
        fade = np.minimum(np.arange(b - a), np.arange(b - a)[::-1]) / 4
        stable = fade.clip(0, 1) * ((175 - span) / 80).clip(0, 1)
        weight = stable * ((reversal - 45) / 115).clip(0, 1)
        delta = (trend - x).clip(-115, 115) * 0.91 * gaussian_filter1d(weight, 1.2)
        result[a:b] *= np.exp2(delta / 1200)
        hold[a:b] = stable
    return result, hold
