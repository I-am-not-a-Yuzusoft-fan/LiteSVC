"""Match Japanese lyric phones to Whisper in order, then refine with CTC."""

import numpy as np
from scipy.special import log_softmax
from ..acoustic.v6_lyrics import force


def reliable(segments):
    for seg in segments:
        if (
            seg["end"] <= seg["start"]
            or seg["avg_logprob"] < -0.65
            or seg["compression_ratio"] > 2.4
        ):
            continue
        if seg["no_speech_prob"] > 0.6 and seg["avg_logprob"] < -0.4:
            continue
        yield seg


def matches(reference, observed):
    """Backtrace exact matches in a minimum edit path, ignoring segment breaks."""
    if not reference or not observed:
        return {}

    # Japanese devoiced I / U and their voiced equivalents.
    def normalize(seq):
        return np.array([{9: 5, 10: 6}.get(v, v) for v in seq])

    a, b = normalize(reference), normalize(observed)
    index = np.arange(len(b) + 1, dtype=np.int32)
    d = np.empty((len(a) + 1, len(b) + 1), np.int32)
    d[0] = index
    for i, x in enumerate(a, 1):
        d[i, 0] = i
        d[i, 1:] = np.minimum(d[i - 1, 1:] + 1, d[i - 1, :-1] + (x != b))
        d[i] = np.minimum.accumulate(d[i] - index) + index
    i, j = len(a), len(b)
    found = {}
    while i and j:
        if a[i - 1] == b[j - 1]:
            found[i - 1] = j - 1
            i -= 1
            j -= 1
        elif d[i, j] == d[i - 1, j - 1] + 1:
            i -= 1
            j -= 1
        elif d[i, j] == d[i - 1, j] + 1:
            i -= 1
        else:
            j -= 1
    return found


def sync(rows, labels, segments, logits, n, encode):
    """Keep one output per cleaned LRC row, including empty interval markers."""
    original = np.array([a for a, _ in rows])
    info = [dict(original_start=a / 100, timing="original") for a in original.tolist()]
    reference = []
    bounds = []
    for seq in labels:
        bounds.append((len(reference), len(reference) + len(seq)))
        reference.extend(seq)
    observed = []
    timing = []
    for seg in reliable(segments):
        try:
            seq = encode(seg["text"].strip())
        except ValueError:
            continue
        observed.extend(seq)
        timing.extend([(round(seg["start"] * 100), round(seg["end"] * 100))] * len(seq))
    pairs = matches(reference, observed)
    if not pairs:
        return rows, info
    lp = log_softmax(logits, axis=1)
    try:
        peaks = force(lp, reference)
    except ValueError:
        return rows, info
    confidence = np.exp(lp[peaks, reference])
    centers = peaks * 2 + 1
    anchors = {}
    for k, (i, j) in enumerate(bounds):
        if i == j:
            continue
        hit = [p for p in range(i, j) if p in pairs]
        ratio = len(hit) / (j - i)
        info[k]["match"] = round(ratio, 3)
        if ratio < 0.65 or len(hit) < 5:
            continue
        lo, hi = timing[pairs[hit[0]]][0], timing[pairs[hit[-1]]][1]
        info[k].update(whisper_start=lo / 100, whisper_end=hi / 100)
        # Whisper chunks can contain several lines. Require matching acoustic
        # peaks within the chunk, not equality of segment and lyric counts.
        good = [p for p in hit if confidence[p] >= 0.01 and lo <= centers[p] < hi]
        if len(good) < max(3, len(hit) * 0.45):
            continue
        valid = np.flatnonzero(confidence[i:j] >= 0.01)
        if len(valid) < (j - i) / 2:
            continue
        first = int(centers[i + valid[0]])
        if first >= hi or (first < lo and good[0] - i > len(hit) // 2):
            continue
        # Leave a little pre-roll at phrase onsets without cutting the previous phone.
        start = max(0, first - 15)
        if i:
            prev = np.flatnonzero(confidence[:i] >= 0.01)
            if len(prev):
                start = max(start, (int(centers[prev[-1]]) + first) // 2)
        anchors[k] = start
    if not anchors:
        return rows, info
    keys = list(anchors)
    pos = original[keys]
    target = np.array(list(anchors.values()))
    moved = np.rint(np.interp(original, pos, target)).astype(int)
    # Outside verified phrases, propagate the nearest offset only for multiple anchors.
    for k in range(len(rows)):
        if k < keys[0] or k > keys[-1]:
            edge = keys[0] if k < keys[0] else keys[-1]
            moved[k] = original[k] + (
                anchors[edge] - original[edge] if len(keys) > 1 else 0
            )
    if n < len(rows) or not len(rows):
        return rows, info
    # Clamp inferred points between fixed anchors while preserving order.
    for k in range(len(rows)):
        moved[k] = max(k, min(n - len(rows) + k, moved[k]))
    for k in reversed(range(len(rows) - 1)):
        moved[k] = min(moved[k], moved[k + 1] - 1)
    result = []
    for k, (_, text) in enumerate(rows):
        a = int(moved[k])
        info[k].update(
            timing="verified"
            if k in anchors
            else "inferred"
            if a != original[k]
            else "original",
            offset=round((a - int(original[k])) / 100, 2),
        )
        result.append((a, text))
    return result, info
