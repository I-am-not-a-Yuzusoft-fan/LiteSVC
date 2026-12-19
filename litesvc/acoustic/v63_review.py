"""One bounded retry on a phrase with weak phone evidence. No reference waveform mixing."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.signal import resample_poly
from scipy.special import softmax
from .v6_pitch import runs
from .v6_tone import spectrum


def evidence(audio, model, tokens):
    from .v6_lyrics import segment_logits

    post = softmax(segment_logits(audio, model), axis=1)
    centres = np.flatnonzero(tokens)
    scores = np.zeros(len(tokens), np.float32)
    for j in centres:
        candidates = post[max(j // 2 - 4, 0) : j // 2 + 5, tokens[j]]
        if len(candidates):
            scores[j] = candidates.max()
    return scores


def acceptable(x, y, role):
    # Same pitch conditioning is mandatory. Check for displaced syllable energy
    # and an increased spectral mismatch with the role's training recordings.
    def level(a):
        a = a[: len(a) // 441 * 441].reshape(-1, 441)
        return np.sqrt(np.mean(a * a, 1) + 1e-9)

    p, q = level(x), level(y)
    if not (0.60 < q.mean() / p.mean() < 1.55):
        return False
    if np.linalg.norm(p - q) > 0.5 * np.linalg.norm(p):
        return False

    def distance(audio):
        diff = (spectrum(audio)[0] - role)[1:-2]
        return np.mean(abs(diff - np.median(diff)))

    return distance(y) < distance(x) + 1.25


def review(a, b, old, new, tokens, gain, role):
    ok = np.zeros(len(tokens), np.float32)
    for left, right in runs(
        maximum_filter1d((tokens > 0) & (gain > 0.8), 35) & (gain > 0.8)
    ):
        k = np.flatnonzero(tokens[left:right]) + left
        if len(k) < 2 or right - left < 16 or gain[left:right].min() < 0.8:
            continue
        weight = 1 + (tokens[k] >= 11).astype(float)
        delta = np.average(new[k] - old[k], weights=weight)
        if delta < 0.06 or np.any((old[k] > 0.5) & (new[k] < 0.15)):
            continue
        sl = slice(left * 441, right * 441)
        if acceptable(a[sl], b[sl], role):
            ok[left:right] = 1
    return gaussian_filter1d(ok, 2) * gain * maximum_filter1d(tokens > 0, 39)


def retry(wave, alternative, f, decoder, tokens, gain, model, role, decode, state):
    if role is None or np.count_nonzero(tokens) < 2:
        return wave
    base = resample_poly(wave, 441, 400)
    old = evidence(base, model, tokens)
    risk = (tokens >= 11) & (old < 0.28) & (gain > 0.8)
    if not risk.any():
        return wave
    # Preserve RNG state of other chunks. Reuse the entire left/right context.
    with torch.random.fork_rng(devices=[f.device.index] if f.is_cuda else []):
        if f.is_cuda:
            torch.cuda.set_rng_state(state, device=f.device)
        else:
            torch.set_rng_state(state)
        units = alternative() if callable(alternative) else alternative
        other = decode(decoder, units, f[None])[0].cpu().numpy()
    candidate = resample_poly(other, 441, 400)
    new = evidence(candidate, model, tokens)
    accepted = review(base, candidate, old, new, tokens, gain, role)
    if not np.any(accepted):
        return wave
    weight = np.interp(
        np.arange(len(wave)) / 400, np.arange(len(tokens)), accepted
    ).astype(np.float32)
    print(
        "辅音复核替换（帧）" if callable(alternative) else "V6.3 复核替换（帧）",
        int(np.sum(accepted > 0.5)),
        flush=True,
    )
    return wave + (other - wave) * weight
