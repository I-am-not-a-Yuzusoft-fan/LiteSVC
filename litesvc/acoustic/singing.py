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
