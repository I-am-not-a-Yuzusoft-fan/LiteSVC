"""Whole-song pitch and pronunciation controls at 100 Hz for V6.3."""

import numpy as np
from scipy.ndimage import maximum_filter1d, gaussian_filter1d, uniform_filter1d

from . import v63_activity as act
from .v62_contour import _bridge, _fundamental, _steps
from .v6_pitch import runs


def correct_notes(audio, f, ridge, events, hum, gain):
    """Use two independent anchors. Never infer pitch in silence or a new note."""
    out = f.copy()
    attack = events[:, act.ATTACK]
    active = events[:, 1:4].sum(1)
    # Reopening the air channel before an attack must not re-enable excitation.
    for _, b in runs(gain == 0):
        stop = min(b + 24, len(f))
        if not np.any(events[b:stop, act.AIR] > 0.45):
            continue
        for j in range(b, stop):
            if hum[j] > 0.01 or attack[j] > 0.23 or active[j] > 0.42:
                break
            # A new consonant may precede the attack posterior by a few frames.
            if (
                np.max(active[j : j + 4]) > 0.7
                and f[j] > 0
                and np.any(
                    (f[j : j + 4] > 0)
                    & (active[j : j + 4] > 0.7)
                    & (abs(12 * np.log2(f[j : j + 4].clip(1) / f[j])) < 1.25)
                )
            ):
                break
            out[j] = 0

    voiced = (out > 0) & (hum < 0.01) & (gain > 0.65)
    notes = 12 * np.log2(out.astype(float).clip(1))
    ridge = 12 * np.log2(ridge.clip(1))
    edges = _steps(notes, voiced)
    for a, b in zip(edges, edges[1:]):
        if b - a > 7 or a < 4 or b + 4 > len(out) or not voiced[a - 3 : b + 3].all():
            continue
        left, right = notes[a - 1], notes[b]
        if abs(left - right) > 4.5 or (notes[a] - left) * (notes[b - 1] - right) <= 0:
            continue
        curve = _bridge(left, right, b - a)
        # Short subharmonic locks can have a confident RMVPE score. Require both
        # the harmonic path and an independent spectral peak on the same line.
        if abs(np.median(notes[a:b] - curve)) > 10 or (
            np.median(abs(ridge[a:b] - curve)) > 1.55
            or np.median(abs(ridge[a:b] - notes[a:b])) < 1.6
            or np.max(attack[a:b]) > 0.5
        ):
            continue
        actual = _fundamental(audio, a, b, curve)
        if actual is None or np.max(abs(actual - curve)) > 1.45:
            continue
        out[a:b] = np.exp2((0.5 * actual + 0.5 * curve) / 12)
    # Late handover to an already audible rival. Require spectral evidence
    # for both parts before the switch and for the old part up to release.
    for stop, _ in runs(gain == 0):
        if stop < 10 or stop + 3 > len(out):
            continue
        candidates = edges[(edges >= max(6, stop - 26)) & (edges < stop - 6)]
        for j in candidates[::-1]:
            if np.any(out[j - 4 : stop] <= 0) or np.any(hum[j - 4 : stop] > 0.01):
                continue
            delta = abs(notes[j] - notes[j - 1])
            if not 2.4 < delta < 7.8 or np.max(attack[j - 2 : stop]) > 0.25:
                continue
            anchor = np.median(notes[j - 4 : j])
            if (
                np.ptp(notes[j - 4 : j]) > 1.75
                or np.median(abs(notes[j:stop] - anchor)) < 2.1
            ):
                continue
            other = _fundamental(audio, j - 3, j, np.full(3, notes[j]))
            if other is None:
                continue
            peak = _fundamental(audio, j, stop, np.full(stop - j, anchor))
            if peak is None or np.max(abs(np.diff(peak))) > 1.55:
                continue
            out[j:stop] = np.exp2(
                gaussian_filter1d(np.r_[notes[j - 1], peak], 1.4)[1:] / 12
            )
            break
    return out


def boundaries(f):
    """Require a stable difference over several time scales for a note edge."""
    notes = 12 * np.log2(f.clip(1))
    cuts = np.zeros(len(f), np.float32)
    for w in (3, 6, 12):
        if len(f) <= 2 * w:
            continue
        mean = uniform_filter1d(notes.astype(float), w)
        valid = uniform_filter1d((f > 0).astype(float), w)
        a = np.arange(w, len(f) - w)
        left = a - w + w // 2
        right = left + w
        delta = abs(mean[left] - mean[right])
        cuts[a] += (
            ((valid[left] > 0.99) & (valid[right] > 0.99))
            * np.clip((delta - 0.8) / 2, 0, 1)
            / 3
        )
    return cuts


def supported_lyrics(guide, match, valid):
    """Extend matched CTC anchors to short weak phones inside a supported phrase."""
    dense = guide[:, 0].cpu().numpy()
    conf = guide[:, 1].cpu().numpy()
    seq = guide[:, 3].cpu().numpy()
    peaks = np.flatnonzero((seq >= 4) & (seq < 46))
    keep = np.zeros(len(guide), bool)
    strength = np.zeros(len(guide), np.float32)
    if not peaks.size:
        return keep, strength
    anchors = (conf[peaks] > 0.5) & (match[peaks] > 0.6) & valid[peaks]
    cuts = (peaks[1:] + peaks[:-1]) // 2
    # Never extrapolate from a lyric line into the following silence or humming.
    for j, center in enumerate(peaks):
        left = peaks[:j][anchors[:j]]
        right = peaks[j + 1 :][anchors[j + 1 :]]
        bracketed = (
            len(left) > 0
            and len(right) > 0
            and center - left[-1] <= 35
            and right[0] - center <= 35
            and valid[left[-1] : right[0] + 1].all()
            and (dense[left[-1] : right[0] + 1] >= 4).all()
        )
        if not anchors[j] and not (bracketed and conf[center] >= 0.03):
            continue
        a = max(center - 12, cuts[j - 1] + 1 if j else 0)
        b = min(center + 13, cuts[j] + 1 if j < len(cuts) else len(guide))
        use = valid[a:b] & (dense[a:b] == seq[center]) & (conf[a:b] > 0)
        keep[a:b] = use
        strength[a:b] = np.maximum(conf[a:b], 0.5 if anchors[j] else 0.28) * use
    return keep, strength


def controls(
    source, track, hum, model, guide, repair, *, v64=False, v65=False, diction36=False
):
    """Return a guide, transition protection and trusted token events at 100 Hz."""
    import torch
    from .v6_lyrics import align, segment_logits

    f = track["f0"]
    n = len(f)
    voiced = track["activity"]
    gain = track["lead_gain"]
    if hum is None:
        hum = np.zeros(n)
    if repair and "ridge" in track:
        fixed = correct_notes(source, f, track["ridge"], voiced, hum, gain)
        change = fixed != f
        track["f0"] = fixed
        track["confidence"][fixed == 0] = 0
        track["competing"][change] = 0
        track["attenuation"][change] = 0
        print("V6.3 音高复核（帧）", int(change.sum()), flush=True)
        f = fixed
    # CTC timestamps are evidence, not a hard transcription.
    logits = segment_logits(source, model)
    observed = align(logits, n)
    centres = observed[:, 3].numpy()
    trusted = observed[:, 1].numpy() / 0.3
    active = voiced[:, 1:4].sum(1)
    support = maximum_filter1d(active, 13)
    lead = np.maximum(support, voiced[:, act.AIR] * 0.8)
    valid = (hum < 0.01) & (lead > 0.35)
    weight = trusted * np.clip(lead * 1.3, 0, 1) * valid
    hint = observed.clone()
    hint[:, 1] = torch.from_numpy(0.48 * weight)
    if guide is not None:
        # A timestamped lyric may be wrong, or refer to the other track.
        ids = guide[:n, 0].cpu().numpy()
        match = np.zeros(n)
        for label in np.unique(ids[ids >= 4]):
            hit = maximum_filter1d(np.where(centres == label, trusted, 0), 15)
            match[ids == label] = hit[ids == label]
        strength = guide[:n, 1].cpu().numpy() * valid * (0.12 + 0.88 * match)
        keep = strength > hint[:, 1].numpy()
        if v65:
            supported, guided = supported_lyrics(guide[:n], match, valid)
            keep |= supported
            strength = np.maximum(strength, guided)
        hint[keep] = guide[:n].cpu()[keep]
        hint[keep, 1] = torch.from_numpy(strength[keep]).float()
        if v65:
            centres = hint[:, 3].numpy()
            weight = np.where(supported, (strength / 0.45).clip(0, 1), weight)
            print(
                "V6.5 有邻近发音支持的歌词音素",
                int(np.sum(supported & (centres >= 4))),
                flush=True,
            )
    # Distinguish quick fricative/closure transients from sustained noise.
    x = source[: n * 441].reshape(n, 441)
    high = np.log(np.mean(np.diff(x, axis=1) ** 2, 1) + 1e-10)
    burst = np.clip((high - uniform_filter1d(high, 15) - 0.45) / 2.7, 0, 1)
    consonant = (centres >= 9) & (centres < 46)
    events = (centres >= 4) & (centres < 46)
    cue = maximum_filter1d(np.where(events, weight, 0), 9)
    consonants = maximum_filter1d(weight * consonant, 11)
    # A melisma alone never implies a new phoneme.
    change = boundaries(f) * cue
    protection = np.maximum.reduce([consonants, 0.65 * cue, burst * valid, change])
    protection = gaussian_filter1d(protection, 1.5) * (hum < 0.01)
    # Open the non-periodic path only when a real onset follows a trusted event.
    opening = maximum_filter1d(consonant * (weight > 0.68), 9) & (
        maximum_filter1d(voiced[:, act.ATTACK], 17) > 0.35
    )
    gain[opening & (hum < 0.01)] = 1
    protected = (gain > 0.2) & (hum < 0.01)
    if diction36:
        from . import v65_transitions

        track["transitions"] = v65_transitions.events(
            guide[:n] if guide is not None else None, observed, valid & protected
        )
        print("辅音到元音候选", len(track["transitions"]), flush=True)
    protection *= protected
    # Never suppress the very component we are trying to restore.
    track["attenuation"] *= 1 - 0.78 * protection
    if v64 or v65:
        from .v64_phone import condition

        hint[~protected, 1] = 0
        hint = condition(hint, logits)
    return (
        hint,
        protection.astype(np.float32),
        np.where(events & (weight > 0.6) & protected, centres, 0).astype(int),
    )


def merge(filtered, full, protection):
    import torch
    from torch.nn.functional import interpolate

    weight = torch.as_tensor(protection, device=filtered.device)
    weight = interpolate(
        weight[None, None], len(filtered), mode="linear", align_corners=False
    )
    return torch.lerp(filtered, full, 0.85 * weight[0].T.to(filtered.dtype))


def projection(bank):
    """Regularized projection onto correlated directions of this role's bank."""
    import torch

    x = bank[:, 768:].float()
    x = x - x.mean(0)
    cov = (x.T @ x) / len(x)
    scale = cov.diagonal().mean().clamp_min(1e-7)
    return torch.linalg.solve(
        cov + torch.eye(768, device=x.device) * (0.18 * scale), cov
    )


def detail(units, content, projector, protect):
    """Restore only short, role-supported changes, not the clip's speaker mean."""
    import torch
    import torch.nn.functional as F

    residual = content.float()[None] - units
    delta = residual - F.avg_pool1d(
        residual.transpose(1, 2), 31, 1, 15, count_include_pad=False
    ).transpose(1, 2)
    change = delta @ projector
    weight = F.avg_pool1d(protect[:, None], 7, 1, 3, count_include_pad=False).transpose(
        1, 2
    )
    ratio = units.norm(dim=-1, keepdim=True) / change.norm(
        dim=-1, keepdim=True
    ).clamp_min(1e-5)
    return units + change * torch.minimum(weight, 0.68 * ratio)
