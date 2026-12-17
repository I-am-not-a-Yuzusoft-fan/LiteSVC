"""V4 Japanese CTC segmentation and bounded phone pooling."""

from functools import lru_cache
import numpy as np
import torch
from torch.nn import functional as F


@lru_cache(maxsize=1)
def session(path):
    import onnxruntime as ort

    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 3
    return ort.InferenceSession(str(path), cfg, providers=["CPUExecutionProvider"])


def phone_logits(audio, path):
    encoder = session(path)
    x = np.asarray(audio, dtype=np.float32)
    x = (x - x.mean()) / max(float(x.std()), 1e-5)
    feeds = {
        i.name: np.ones((1, len(x)), dtype=np.int64)
        if i.name == "attention_mask"
        else x[None]
        for i in encoder.get_inputs()
    }
    return encoder.run(None, feeds)[0][0]


def recognize(audio, path):
    logits = phone_logits(audio, path)
    labels = logits.argmax(1)
    peaks = np.flatnonzero((labels >= 4) & (labels != np.r_[-1, labels[:-1]]))
    return (peaks * 320 + 200) / 16000, labels[peaks]


def compress(codes, seconds, peaks, labels):
    # Quantize only stable vowel interiors, retaining consonants and transitions.
    if not len(peaks):
        return codes
    t = seconds.cpu().numpy()
    ids = np.searchsorted((peaks[1:] + peaks[:-1]) / 2, t)
    vowels = (labels[ids] >= 4) & (labels[ids] <= 10)
    # Split long notes to avoid erasing diphthongs or crossing missing CTC peaks.
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    spans = np.cumsum(np.r_[True, ids[1:] != ids[:-1]]) - 1
    groups = spans * (len(t) + 1) + (np.arange(len(t)) - starts[spans]) // 9
    _, idx = np.unique(groups, return_inverse=True)
    index = torch.as_tensor(idx, dtype=torch.long, device=codes.device)
    pooled = torch.zeros_like(codes).index_add_(0, index, codes)
    centers = F.normalize(pooled[index], dim=-1)
    valid = vowels & (np.abs(t - peaks[ids]) < 0.20)
    return torch.where(
        torch.as_tensor(valid, device=codes.device)[:, None], centers, codes
    )


def presence(y, rate=44100, db=3.0):
    """Restore articulation on synthesized audio without mixing source harmonics."""
    from scipy.signal import butter, sosfiltfilt

    if len(y) < 64:
        return y
    band = sosfiltfilt(
        butter(2, [2300, 7650], btype="bandpass", fs=rate, output="sos"), y
    )
    out = y + (10 ** (db / 20) - 1) * band
    return (out / max(1.0, np.max(np.abs(out)) / 0.97)).astype(np.float32)


def protect_attacks(dry, shaped, amount):
    """Restore synthesized transients where identity shaping masks releases."""
    weight = attack_weights(dry, amount)
    out = shaped + (dry - shaped) * weight
    return (out / max(1.0, abs(out).max() / 0.97)).astype(np.float32)


def attack_weights(dry, amount):
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, sosfilt

    high = sosfilt(butter(2, 3200, btype="highpass", fs=44100, output="sos"), dry)

    def level(x):
        return (
            np.maximum(uniform_filter1d(np.square(x, dtype=np.float64), 882), 0) ** 0.5
        )

    rms = level(dry)
    hiss = level(high) / (rms + 0.001)
    onset = rms / (uniform_filter1d(rms, 4410) + 0.001)
    alpha = np.clip(np.maximum((hiss - 0.12) * 3, (onset - 1.12) * 1.9), 0, 1)
    weight = amount * (0.12 + 0.88 * uniform_filter1d(alpha, 661))
    return weight.astype(np.float32)
