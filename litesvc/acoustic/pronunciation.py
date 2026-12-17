"""Repair localized pronunciation errors in ContentVec space before NSF synthesis."""

import torch


def retarget(clips, edits, donors):
    # Anchors are CTC emission times. Both HuBERT encoders use 320/16000 s frames.
    for offset, size, c, f in clips:
        u = c.clone()
        for time, cv, rank in edits:
            if cv not in donors:
                raise ValueError(f"Missing pronunciation {cv}")
            center = round((time - offset / 44100 - 0.0125) / 0.02)
            if center < -8 or center >= len(c) + 6:
                continue
            examples = donors[cv]
            exemplar = examples[rank % len(examples)].to(c)
            indices = torch.arange(-6, 9, device=c.device)
            valid = (center + indices >= 0) & (center + indices < len(c))
            # Focus on the closure, release and early vowel. Leave the sustain intact.
            alpha = ((5.8 - (indices.float() + 0.5).abs()) / 2.7).clamp(0, 0.96)
            loc = center + indices[valid]
            u[loc] = torch.lerp(
                c[loc].float(), exemplar[valid].float(), alpha[valid, None]
            ).to(c)
        yield offset, size, u, f


def splice(original, corrected, edits, rate=44100):
    import numpy as np

    if original.shape != corrected.shape:
        raise ValueError("Mismatched duration")
    weight = np.zeros(len(original), dtype=np.float32)
    for t, _, _ in edits:
        if not 0 <= t < len(original) / rate:
            raise ValueError("Pronunciation anchor outside audio")
        center = round(t * rate)
        n = round(0.175 * rate)
        lo = max(0, center - n)
        hi = min(len(original), center + n)
        dt = np.abs(np.arange(lo, hi) - center) / rate
        w = 0.5 + 0.5 * np.cos(np.pi * np.clip((dt - 0.115) / 0.06, 0, 1))
        weight[lo:hi] = np.maximum(weight[lo:hi], w)
    return original + (corrected - original) * weight


def exemplars(clips, anchors, bank):
    """Add timed, correctly pronounced examples to a private role's unit bank."""
    result = dict(bank)
    for cv, time in anchors.items():
        matches = []
        for offset, _, c, _ in clips:
            i = round((time - offset / 44100 - 0.0125) / 0.02)
            if 6 <= i < len(c) - 8:
                matches.append((min(i, len(c) - 1 - i), c[i - 6 : i + 9]))
        if not matches:
            raise ValueError(f"No context around {time} for {cv}")
        result[cv] = [max(matches, key=lambda p: p[0])[1].clone()]
    return result


def select_edits(edits, candidates, tolerance=0.075):
    """Prefer exact consonant and vowel pairs. Keep the input if no candidate qualifies."""
    accepted = {}
    for time, cv, _ in edits:
        for key, tokens in candidates.items():
            local = [
                (t, label.lower())
                for t, label in tokens
                if time - tolerance <= t <= time + 0.11
            ]
            if "".join(label for _, label in local) == cv.lower():
                if key != "original":
                    accepted.setdefault(key, []).append((time, cv, 0))
                break
    return accepted
