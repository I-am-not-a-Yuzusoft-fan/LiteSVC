"""Inference-only sustain controls for V6. All contours use 10 ms frames."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d, uniform_filter1d


from .articulation import transition_weight
from .singing import steady_notes


def contour(f, confidence, repair=True):
    # Salience is not calibrated probability. Keep true unvoiced frames silent.
    reliability = np.clip((confidence - 0.03) / 0.32, 0, 1)
    voiced = f > 0
    strength = gaussian_filter1d(reliability * voiced, 1.4) * voiced
    hz, hold = steady_notes(f, repair)
    cents = 1200 * np.log2(np.maximum(hz, 1).astype(float))
    cuts = (
        np.flatnonzero((np.abs(np.diff(cents)) > 165) | (voiced[1:] != voiced[:-1])) + 1
    )
    edges = np.r_[0, cuts, len(f)]
    for a, b in zip(edges, edges[1:]):
        if b - a < 22 or not voiced[a]:
            continue
        x = cents[a:b]
        # Retain monotone glides, including terminal scoops. Downweight
        # uncertain pitches in the trend, without extending voicing.
        weights = 0.12 + strength[a:b]
        trend = gaussian_filter1d(x * weights, 4) / gaussian_filter1d(weights, 4)
        pad = np.pad(x, 7, mode="edge")
        travel = np.convolve(abs(np.diff(pad)), np.ones(14), "valid")
        reversal = (travel - abs(pad[14:] - pad[:-14])).clip(0)
        tail = np.clip((np.arange(a, b) - b + 18) / 14, 0, 1)
        stable = np.maximum(hold[a:b], tail * (1 - strength[a:b]))
        blend = (
            stable * np.clip(reversal / 30, 0, 1) * (0.55 + 0.35 * (1 - strength[a:b]))
        )
        hz[a:b] *= np.exp2(blend * np.clip(trend - x, -85, 85) / 1200)
    return hz, hold, strength


def reference(raw, ref, hz, hold, strength):
    # Only filter the retrieval residual. Keep the original linguistic path.
    edge = transition_weight(raw, hz)
    gate = torch.as_tensor(
        hold * (0.6 + 0.4 * strength), device=raw.device, dtype=raw.dtype
    ) * (1 - edge)
    delta = ref - raw
    total = delta.clone()
    count = torch.ones_like(gate)
    for i in range(1, min(6, len(raw))):
        pair = (1 - i / 6) * gate[i:] * gate[:-i]
        total[i:] += pair[:, None] * delta[:-i]
        total[:-i] += pair[:, None] * delta[i:]
        count[i:] += pair
        count[:-i] += pair
    return torch.lerp(ref, raw + total / count[:, None], 0.8 * gate[:, None]), gate


def envelope(part, source, gain, gate, strength):
    # Correct residual pumping after V6 level transfer. Use short output
    # windows and a slower reference, with bounded gain at weak releases.
    idx = np.minimum(np.arange(len(gate)) * 441 + 220, len(part) - 1)

    def rms(x, width):
        return np.sqrt(uniform_filter1d(x.astype(float) ** 2, width)[idx].clip(0))

    target = rms(source, 5292)
    observed = rms(part * gain, 1764)
    correction = gaussian_filter1d(np.log((target + 0.003) / (observed + 0.003)), 1.4)
    correction = np.clip(correction, -0.45, 0.38 * strength)
    control = gaussian_filter1d(gate * correction, 1)
    gain *= np.exp(np.interp(np.arange(len(part)), idx, control))
    return part * np.minimum(gain, 3.5)
