"""Whole-song V6.3 activity decoding and release of an established lead."""

import numpy as np
from scipy.ndimage import maximum_filter1d
from .v6_pitch import runs
from . import v63_activity as act


def delayed_phones(primary, secondary, loud, soft):
    """Compare 20 ms phone posteriors and relative energy across a drifting lag."""
    from scipy.special import softmax

    def peaks(logits):
        post = softmax(logits, axis=-1)[:, 4:46]
        score = post.max(1)
        ids = post.argmax(1)
        valid = (score >= 0.26) & (score == maximum_filter1d(score, 3))
        return np.flatnonzero(
            valid & ((ids != np.roll(ids, 1)) | (score > np.roll(score, 1)))
        ), np.sqrt(post)

    past, p = peaks(primary)
    now, q = peaks(secondary)
    result = np.zeros(len(primary), np.float32)
    # Require two independent events that are not also sung by the lead now.
    for i in range(len(now) - 2):
        group = now[i : i + 3]
        if group[2] - group[0] > 80 or len(set(q[group].argmax(1))) < 2:
            continue
        concurrent = sum((p[max(0, t - 3) : t + 4] @ q[t]).max() > 0.48 for t in group)
        if concurrent > 1:
            continue
        for j in np.flatnonzero((past <= group[0] - 6) & (past >= group[0] - 150)):
            src = past[j : j + 3]
            if len(src) < 3:
                continue
            lag = group - src
            if lag.min() < 6 or lag.max() > 150 or abs(np.diff(lag)).max() > 8:
                continue
            sim = (p[src] * q[group]).sum(1)
            if sim.min() < 0.35 or sim.mean() < 0.58:
                continue
            # Absolute level may differ substantially for a backing vocal.
            ratio = np.log((soft[group] + 1e-6) / (loud[src] + 1e-6))
            score = sim.mean() * np.exp(-0.35 * ratio.std())
            region = result[max(0, group[0] - 4) : group[-1] + 6]
            np.maximum(region, score, out=region)
    return result


def track_memory(hz, bands, backing):
    """Associate both candidates by motion and envelope, never by energy rank."""
    notes = 12 * np.log2(hz.clip(1))
    features = bands / np.linalg.norm(bands, axis=2, keepdims=True).clip(1e-6)
    history = np.zeros_like(backing)
    velocity = np.zeros(2)
    for i in range(1, len(hz)):
        delta = notes[i, None, :] - notes[i - 1, :, None]
        error = abs(delta - velocity[:, None])
        cost = error.clip(max=4) + 0.8 * (1 - features[i - 1] @ features[i].T)
        prev = [1, 0] if cost[0, 1] + cost[1, 0] < cost[0, 0] + cost[1, 1] else [0, 1]
        move = delta[prev, [0, 1]]
        velocity = np.where(abs(move) < 1.5, 0.6 * velocity[prev] + 0.4 * move, 0)
        memory = np.maximum(history[i - 1], backing[i - 1])[prev]
        history[i] = memory * np.where(abs(move) < 1.8, 0.961, 0.0)
    return history


def activity_path(risk, attack, release):
    """Three-state Viterbi. Interim releases are reversible, absence is explicit."""
    n = len(risk)
    trace = np.empty((n, 3), np.int8)
    # Costs for singing, releasing and absent. Short gaps should not restart a word.
    score = np.array([0.0, -2.0, 0.0])
    transition = np.array([[0.0, -0.8, -3.0], [-0.6, 0.0, -0.8], [-2.4, -3.0, 0.0]])
    emission = np.column_stack(
        [0.59 - risk, -0.14 + 0.5 * release - abs(risk - 0.55) * 0.4, risk - 0.59]
    )
    for i in range(n):
        step = score[:, None] + transition
        step[2, 0] += 2.3 * attack[i]
        trace[i] = step.argmax(0)
        score = step.max(0) + emission[i]
    path = np.empty(n, np.int8)
    state = score.argmax()
    for i in reversed(range(n)):
        path[i] = state
        state = trace[i, state]
    return path


def cleanup(f, hz, history, candidate, prob, events, space, hum):
    """Protect short closures and breaths. Release only with corroborating evidence."""
    n = len(f)
    level, noise, spread = space[:, 0], space[:, 2], space[:, 3]
    drop = np.clip((-level - 0.85) / 1.4, 0, 1)
    diffuse = np.clip((spread - 0.19) / 0.55, 0, 1)
    weak = 1 - prob[:, :, 1].max(1)
    no_lead = events[:, [act.QUIET, act.ROOM, act.BACKING]].sum(1)
    air = events[:, act.AIR]
    attack = events[:, act.ATTACK]
    release = events[:, act.RELEASE]
    # Use the nearest tracked candidate, including its history before a slot swap.
    distance = abs(12 * np.log2(hz / f[:, None].clip(1)))
    t = np.arange(n)
    k = distance.argmin(1)
    previous = np.where(distance[t, k] < 1.25, history[t, k], 0)
    rejected = previous * np.maximum(candidate[t, k, 2], prob[t, k, 2])
    risk = 0.55 * no_lead + 0.19 * drop + 0.12 * diffuse + 0.14 * weak + 0.20 * rejected
    # No hard gate on absolute volume, stereo position or unvoiced F0.
    evidence = (drop > 0.12) | (diffuse > 0.28) | (rejected > 0.36)
    risk = np.where(evidence & (no_lead > 0.38), risk, risk.clip(max=0.28))
    # Breaths can be far below a vowel. Preserve their broadband attack even
    # if a long reverb has made the neural state uncertain.
    breath = (f == 0) & (noise > 0.55) & (level > -6)
    protect = (hum > 0.01) | (air > 0.24) | maximum_filter1d(breath, 5)
    onset = maximum_filter1d(attack, 7)
    risk = np.where(protect | (onset > 0.45), 0, risk)
    path = activity_path(risk, onset, release)
    absent = (path == 2) & ~protect
    # Protect the next word before the vowel peak and keep nonperiodic consonants.
    restart = maximum_filter1d((onset > 0.4) | protect, 7)
    absent[restart] = False
    gain = np.ones(n, np.float32)
    pitch = f.copy()
    rerouted = np.zeros(n, bool)
    exited = np.zeros(n, bool)
    for a, b in runs(absent):
        if b - a < 4:
            continue
        start = a
        # A continuing overdub can become louder just before the lead disappears.
        # Follow the old part into its release, never interpolate across voices.
        for j in range(max(1, a - 14), min(a + 1, b)):
            if min(f[j - 1], f[j]) <= 0 or abs(12 * np.log2(f[j] / f[j - 1])) < 1.8:
                continue
            if np.any(protect[j - 1 : a + 1]) or np.max(onset[j - 1 : a + 1]) > 0.4:
                continue
            if previous[j] < 0.44 or level[j] > -0.6 or prob[j, k[j], 1] > 0.66:
                continue
            start = j
            break
        if start < a:
            anchor = f[start - 1]
            for j in range(start, min(a, start + 9)):
                if not f[j]:
                    break
                gap = abs(12 * np.log2(hz[j] / anchor))
                pos = gap.argmin()
                if gap[pos] > 2.2 or abs(12 * np.log2(f[j] / anchor)) < 1.45:
                    break
                # Limit slew only on the decaying branch.
                anchor *= 2 ** (
                    np.clip(12 * np.log2(hz[j, pos] / anchor), -0.42, 0.42) / 12
                )
                pitch[j] = anchor
                rerouted[j] = True
            a = start + int(rerouted[start:a].sum())
        elif a and f[a - 1] > 0:
            # Allow a tracked vowel to decay instead of fading seven frames
            # before the estimated offset. Never carry it through a pause,
            # into a new register or onto an already rejected rival.
            stop = min(b, a + 8)
            while a < stop and f[a] > 0:
                if abs(12 * np.log2(f[a] / f[a - 1])) > 1.2 or rejected[a] > 0.5:
                    break
                a += 1
            if b - a < 4:
                continue
            start = a
        exited[a:b] = True
        # The release ends at silence, then reopens ahead of the next attack.
        left = max(0, min(a - 7, start - 1))
        if a > left:
            blocked = np.flatnonzero(protect[left:a] | (onset[left:a] > 0.45))
            if len(blocked):
                left += blocked[-1] + 1
        gain[left:a] = np.minimum(
            gain[left:a],
            np.cos(np.linspace(0, np.pi / 2, a - left, endpoint=False)) ** 2,
        )
        gain[a:b] = 0
        fade = min(3, (b - a) // 2)
        if b < n and fade:
            gain[b - fade : b] = np.sin(np.arange(fade) * np.pi / (2 * fade)) ** 2
    pitch[exited] = 0
    return pitch, gain, rerouted, exited


def protect(track, obs, prob, inputs, hum, mid, side, models, phones=None):
    space = act.evidence(mid, side, len(hum))
    candidate, events = act.predict(models, np.column_stack([inputs, space]))
    delay = inputs.reshape(len(hum), 2, -1)[:, :, 7:9]
    repeated = (delay[:, :, 0] > 0.34) & (delay[:, :, 1] > 0.015)
    backing = np.maximum(prob[:, :, 2], candidate[:, :, 2]) * (0.9 + 0.1 * repeated)
    if phones is not None:
        # Seed only the competing track in overlap. Its identity can outlast
        # the overlap, even when it becomes the louder or sole candidate.
        distance = abs(np.log2(obs[0] / track["f0"][:, None].clip(1)))
        index = np.arange(len(hum)), distance.argmax(1)
        backing[index] += (1 - backing[index]) * phones
    history = track_memory(obs[0], obs[4], backing)
    original = track["f0"]
    f, gain, rerouted, exited = cleanup(
        original, obs[0], history, candidate, prob, events, space, hum
    )
    # Don't apply the old rejection mask against the newly retained voice.
    track["f0"] = f
    track["confidence"] = np.where(exited, 0, track["confidence"])
    track["competing"][rerouted | exited] = 0
    track["attenuation"][rerouted | exited] = 0
    track["lead_gain"] = gain
    track["activity"] = events
    print(
        "V6.3 主唱保护（10 ms 帧）",
        dict(
            released=int(((original > 0) & exited).sum()),
            continued=int(rerouted.sum()),
            protected_hum=int((hum > 0.01).sum()),
            delayed_phones=int(np.count_nonzero(phones)) if phones is not None else 0,
        ),
        flush=True,
    )


def hold_reference(ref, pitch, gain):
    """Keep the last voiced retrieval through a fade, never across an onset."""
    indices = np.arange(len(pitch))
    falling = (gain < 1) & (gain > 0) & (np.diff(gain, prepend=1) < 0)
    for a, b in runs(falling):
        if a and np.all(pitch[a - 1 : b] > 0):
            indices[a:b] = a - 1
    return ref[indices]


def envelope(wave, gain):
    """Final gate after RMS matching, role EQ and hum synthesis."""
    out = wave.copy()
    if not len(gain):
        return out
    for lo in range(0, len(wave), 441000):
        hi = min(len(wave), lo + 441000)
        times = np.arange(min(lo // 441, len(gain) - 1), min(hi // 441 + 2, len(gain)))
        if len(times) and np.any(gain[times] < 1):
            out[lo:hi] *= np.interp(np.arange(lo, hi) / 441, times, gain[times])
    return out
