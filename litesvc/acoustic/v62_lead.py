"""Song-local delay evidence and a speaker-independent vocal part discriminator."""

import numpy as np
import torch
from torch import nn
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.signal import stft, resample_poly
from .v6_pitch import HZ, runs

FORMAT = "lead-v62-1"
WEIGHTS = "lead-v62.pt"
ORDERS = np.arange(1, 13)
BINS = np.rint(HZ[:, None] * ORDERS[:6] * 2048 / 16000).astype(int)


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-7)


def observations(audio, frames):
    """16 kHz mono. Preserve the phonetic envelope of each candidate separately."""
    pad = np.pad(audio, (480, 480))
    block = []
    for start in range(0, frames, 320):
        end = min(start + 320, frames)
        z = stft(
            pad[start * 160 : (end + 5) * 160],
            16000,
            nperseg=960,
            noverlap=800,
            nfft=2048,
            boundary=None,
            padded=False,
        )[2]
        mag = np.abs(z.T)
        height = mag.max(1, keepdims=True).clip(1e-7)
        scaled = mag / height
        spectrum = scaled[:, BINS.clip(0, 1024)] * (BINS <= 1024)
        # Detect quiet secondary fundamentals even when RMVPE has only one peak.
        energy = spectrum**0.65 @ (ORDERS[:6] ** -0.65).astype(np.float32)
        energy *= 0.5 + 0.5 * spectrum[:, :, 0] ** 0.35
        first = energy.argmax(1)
        distance = np.abs(np.arange(len(HZ)) - first[:, None])
        local = energy == maximum_filter1d(energy, 7, axis=1)
        valid = local & (distance >= 8) & (distance <= 51)
        second = (energy * valid).argmax(1)
        second = np.where(valid.any(1), second, first)
        indices = np.stack((first, second), axis=1)
        t = np.arange(len(mag))[:, None]
        hz = HZ[indices]
        partial = hz[:, :, None] * ORDERS
        bins = np.rint(partial * 2048 / 16000).astype(int)
        harmonic = scaled[t[:, :, None], bins.clip(0, 1024)] * (bins < 1024)
        # Soft mask downweights partials shared by both hypothesized voices.
        ratio = partial / hz[:, ::-1, None]
        shared = np.abs(ratio - ratio.round()) * hz[:, ::-1, None] < 32
        isolated = harmonic * (1 - 0.85 * shared)
        strength = energy[t, indices]
        bands = np.zeros((*indices.shape, 12), np.float32)
        band = np.clip(np.log2(partial / 150) * 2, 0, 11).astype(int)
        np.add.at(bands, (t[:, :, None], np.arange(2)[None, :, None], band), isolated)
        block.append((hz, strength, harmonic, isolated, bands, height))
    return tuple(np.concatenate(x) for x in zip(*block))


def delay_attention(bands, weights):
    """Cosine sequence matching to earlier dominant vowels, allowing local time drift."""
    # 40 ms keys. Compare changes too: a single sustained vowel isn't a repeated phrase.
    x = normalize(np.sqrt(bands[::4]))
    valid = weights[::4]
    hist = x[:, 0]
    dyn = normalize(x - uniform_filter1d(x, 21, axis=0))
    n = len(x)
    lag = np.arange(3, 76)
    best = []
    for a in range(0, n, 512):
        start = max(a - 12, 0)
        stop = min(a + 524, n)
        idx = np.arange(start, stop)[:, None] - lag
        earlier = idx.clip(0)
        confident = (idx >= 0) * valid[earlier]
        sim = np.einsum("tcd,tld->tcl", x[start:stop], hist[earlier])
        change = np.einsum("tcd,tld->tcl", dyn[start:stop], dyn[earlier, 0])
        local = (0.6 * sim + 0.4 * change) * confident[:, None]
        context = uniform_filter1d(
            maximum_filter1d(local, 3, axis=2), 19, axis=0, mode="constant"
        )
        # Evidence for a delayed candidate is discounted if both match equally.
        best.append(context[a - start : a - start + 512].max(2))
    return np.repeat(np.concatenate(best), 4, axis=0)[: len(bands)]


def features(obs):
    hz, score, harmonic, isolated, bands, height = obs
    relative = score / score[:, :1].clip(1e-6)
    valid = (height[:, 0] > 1e-5) * np.clip((1 - relative[:, 1]) / 0.25, 0, 1)
    delay = delay_attention(bands, valid)
    level = np.log(height / maximum_filter1d(height, 301, axis=0).clip(1e-7)).clip(
        -7, 0
    )
    jump = np.abs(np.diff(np.log2(hz), axis=0, prepend=np.log2(hz[:1])))
    continuity = np.minimum(
        jump, abs(np.log2(hz) - np.log2(np.vstack([hz[:1], hz[:-1]])[:, ::-1]))
    )
    scalar = np.stack(
        [
            score,
            relative,
            isolated.max(2),
            np.sqrt((isolated**2).mean(2)),
            np.broadcast_to(level, hz.shape),
            jump,
            continuity,
            delay,
            delay - delay[:, ::-1],
        ],
        axis=2,
    )
    x = np.concatenate([scalar, harmonic[:, :, :6], isolated[:, :, :6]], axis=2)
    return np.ascontiguousarray(x.reshape(len(hz), -1), dtype=np.float32)


class LeadJudge(nn.Module):
    """Joint predictions for two simultaneous candidates: other, lead, overdub."""

    def __init__(self):
        super().__init__()
        self.input = nn.Conv1d(42, 96, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(96, 96, 5, padding=2 * d, dilation=d, groups=96),
                nn.Conv1d(96, 192, 1),
                nn.GLU(1),
                nn.Dropout(0.08),
            )
            for d in (1, 2, 4, 8, 16, 32, 64)
        )
        self.output = nn.Conv1d(96, 6, 1)

    def forward(self, x):
        y = self.input(x.transpose(1, 2))
        for block in self.blocks:
            y = y + block(y)
        return self.output(y).transpose(1, 2).reshape(*x.shape[:2], 2, 3)


def predict(model, inputs):
    """Same receptive field for full tracks and bounded inference windows."""
    parts = []
    with torch.inference_mode():
        for start in range(0, len(inputs), 2000):
            left = max(0, start - 300)
            x = torch.from_numpy(inputs[left : start + 2300])[None]
            parts.append(
                model(x)[0, start - left : start - left + 2000].softmax(-1).numpy()
            )
    return np.concatenate(parts)


def lead_path(f, candidates, probability):
    """Three-state Viterbi path. Abstention retains the original tracked contour."""
    chosen = np.zeros(len(f), np.int64)
    for a, b in runs(f > 0):
        if b - a < 8:
            continue
        pitches = np.column_stack([f[a:b], candidates[a:b]])
        distance = abs(np.log2(pitches[:, 1:] / pitches[:, :1]))
        p = probability[a:b]
        # If neither candidate agrees with RMVPE, keep its decision.
        anchored = distance.min(1) < 0.09
        strong = (p[:, :, 1] > 0.72) & (p[:, ::-1, 2] > 0.45) & anchored[:, None]
        original = np.where(strong.any(1), 0.42, 0.93)
        emission = np.log(
            np.column_stack((original, np.where(strong, p[:, :, 1], 0.08)))
        )
        total = emission[0]
        back = []
        for i in range(1, b - a):
            delta = np.abs(np.log2(pitches[i - 1, :, None] / pitches[i, None, :]))
            step = total[:, None] - np.minimum((delta * 10) ** 2, 3.5)
            back.append(step.argmax(0))
            total = step.max(0) + emission[i]
        path = [total.argmax()]
        for parent in reversed(back):
            path.append(parent[path[-1]])
        chosen[a:b] = path[::-1]
    return chosen


def token_lag(main, rival, n):
    """Match ordered CTC tokens with a moving delay, excluding shared syllables."""

    def peaks(ids):
        return np.flatnonzero((ids >= 4) & (ids < 46) & (ids != np.r_[-1, ids[:-1]]))

    history = peaks(main)
    query = peaks(rival)
    result = np.zeros(n, bool)
    for i in range(len(query) - 2):
        group = query[i : i + 3]
        labels = rival[group]
        if group[-1] - group[0] > 80 or len(set(labels)) < 2:
            continue
        # Require at least two distinct token events absent from the concurrent lead.
        if sum(k in main[max(0, t - 3) : t + 4] for t, k in zip(group, labels)) > 1:
            continue
        for j in np.flatnonzero(
            (history <= group[0] - 6) & (history >= group[0] - 150)
        ):
            source = history[j : j + 3]
            if len(source) < 3 or not np.array_equal(main[source], labels):
                continue
            lag = group - source
            if lag.min() >= 6 and lag.max() <= 150 and np.max(abs(np.diff(lag))) <= 8:
                result[max(0, 2 * group[0] - 8) : 2 * group[-1] + 9] = True
                break
    return result


def phone_memory(dry, models, f, rival, eligible, *, history=None):
    """Temporary soft harmonic masks for the CTC comparison only."""
    from .v6_pitch import filter_harmony
    from .v6_lyrics import segment_logits

    n = len(f)
    matched = np.zeros(n, bool)
    # Keep utterance context on both sides, including the maximum lead-in.
    for a, b in runs(maximum_filter1d(eligible, 161)):
        if eligible[a:b].sum() < 20:
            continue
        start = max(0, a - 300)
        stop = min(n, b + 50)
        y = dry[start * 441 : stop * 441]

        def read(keep, remove):
            track = dict(
                f0=keep[start:stop],
                competing=np.where(eligible[start:stop], remove[start:stop], 0),
                attenuation=np.full(stop - start, 0.93, np.float32),
            )
            view = filter_harmony(y, track)
            logits = segment_logits(view, models / "ja/model_q4.onnx")
            if history is not None:
                samples = view[: len(logits) * 882].reshape(len(logits), 882)
                levels.append(np.sqrt(np.mean(samples**2, axis=1)))
            return logits

        levels = []
        primary = read(f, rival)
        secondary = read(rival, f)
        matched[start:stop] |= token_lag(
            primary.argmax(1), secondary.argmax(1), stop - start
        )
        if history is not None:
            from .v63_lead import delayed_phones

            repeated = delayed_phones(primary, secondary, *levels)
            target = history[start : start + 2 * len(repeated)]
            np.maximum(target, np.repeat(repeated, 2), out=target)
    return matched & eligible


def select(track, obs, prob, inputs, hum, *, audio=None, models=None, history=None):
    """Protect unison, solo, uncertain frames, shared partials and wordless melody."""
    from scipy.ndimage import gaussian_filter1d

    f = track["f0"]
    hz = obs[0]
    t = np.arange(len(f))
    confidence = track["confidence"]
    eligible = (f > 0) & (confidence > 0.09) & (hum < 0.05)
    safe = np.maximum(f, 1)
    path = lead_path(f, hz, prob)
    candidate = hz[t, np.maximum(path - 1, 0)]
    change = (
        eligible
        & (path > 0)
        & (abs(np.log2(candidate / safe)) > 0.11)
        & (abs(np.log2(candidate / safe)) < 0.85)
    )
    revised = f.copy()
    for a, b in runs(change):
        if b - a >= 7:
            revised[a:b] = np.exp2(gaussian_filter1d(np.log2(candidate[a:b]), 1.2))
    recovered = 0
    if audio is not None and "ridge" in track:
        from .v62_contour import recover

        restored = recover(revised, confidence, track["ridge"], audio, hum)
        recovered = int(np.count_nonzero(restored != revised))
        revised = restored
    near = abs(np.log2(hz / np.maximum(revised[:, None], 1))).argmin(1)
    far = 1 - near
    rival = hz[t, far]
    evidence = inputs.reshape(len(f), 2, -1)
    delay = evidence[t, far, 7]
    match = evidence[t, far, 8]
    gap = abs(np.log2(rival / np.maximum(revised, 1)))
    supported = (
        (abs(np.log2(hz[t, near] / np.maximum(revised, 1))) < 0.09)
        & (gap > 0.135)
        & (gap < 0.85)
    )
    # No melody loss for a delayed solo repetition or a loud isolated vowel.
    simultaneous = (
        eligible
        & supported
        & (evidence[t, far, 2] > 0.095)
        & (evidence[t, near, 2] > 0.095)
    )
    conf = prob[t, far, 2] * prob[t, near, 1]
    repeated = (delay > 0.34) & (match > 0.015)
    # Prefer abstention when the rejected voice itself has substantial lead support.
    preserve = (prob[t, far, 1] > 0.18) | (prob[t, near, 1] < 0.68)
    phones = np.zeros(len(f), bool)
    if audio is not None:
        phones = phone_memory(
            audio, models, revised, rival, simultaneous & (conf > 0.12), history=history
        )
        if history is not None:
            history *= simultaneous & ~preserve
    detected = (
        simultaneous
        & ~preserve
        & ((conf > 0.62) | ((conf > 0.30) & repeated) | ((conf > 0.16) & phones))
    )
    gain = np.zeros_like(f)
    for a, b in runs(maximum_filter1d(detected, 7)):
        if detected[a:b].sum() < 9:
            continue
        gain[a:b] = np.where(
            detected[a:b],
            0.32 + 0.5 * conf[a:b] + 0.12 * (repeated[a:b] | phones[a:b]),
            0,
        )
    gain = gaussian_filter1d(gain, 2) * simultaneous * ~preserve
    return dict(
        f0=revised,
        confidence=confidence,
        competing=np.where(gain > 0.04, rival, 0).astype(np.float32),
        attenuation=gain.astype(np.float32),
    ), dict(
        overlap=int((gain > 0.04).sum()),
        delayed=int(((gain > 0.04) & (repeated | phones)).sum()),
        phone_matches=int(((gain > 0.04) & phones).sum()),
        corrected=int(np.count_nonzero(f != revised)),
        recovered=recovered,
        uncertain=int((simultaneous & (gain <= 0.04)).sum()),
    )


def analyze(
    dry, models, tracker, guide=None, *, humming=True, repair=True, v63=False, side=None
):
    """Shared preprocessing before ContentVec/Whisper; no per-track fitting."""
    from . import v6_pitch, v6_hum

    n = len(dry) // 441
    track = v6_pitch.timeline(dry, tracker, keep_ridge=repair)
    if n < 40:
        return dry, track, None
    state = torch.load(models / WEIGHTS, map_location="cpu", weights_only=True)
    if state["format"] != FORMAT:
        raise ValueError("Incompatible lead discriminator")
    with torch.random.fork_rng(devices=[]):
        judge = LeadJudge()
    judge.load_state_dict(state["weights"], strict=True)
    judge.eval()
    mask = (
        v6_hum.detect(dry, models, track, guide) if humming else np.zeros(n, np.float32)
    )
    if mask.any():
        v6_hum.trace(dry, track, mask)
    mid = resample_poly(dry, 160, 441).astype(np.float32)
    obs = observations(mid, n)
    inputs = features(obs)
    prob = predict(judge, inputs)
    history = np.zeros(n, np.float32) if v63 else None
    selected, stats = select(
        track, obs, prob, inputs, mask, audio=dry, models=models, history=history
    )
    if v63:
        from .v63_lead import protect

        if side is not None:
            if side.shape != dry.shape:
                raise ValueError("Stereo reference and vocal length differ")
            side = resample_poly(side, 160, 441).astype(np.float32)
        protect(selected, obs, prob, inputs, mask, mid, side, models, history)
        if "ridge" in track:
            selected["ridge"] = track["ridge"]
    print(
        "V6.2 主唱判别（10 ms 帧）", stats, "hum", int((mask > 0.5).sum()), flush=True
    )
    return (
        v6_pitch.filter_harmony(dry, selected),
        selected,
        mask if mask.any() else None,
    )
