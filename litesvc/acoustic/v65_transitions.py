"""Role-only consonant to vowel trajectories for the V3.6 content branch."""

from collections import defaultdict

import torch
from torch.nn import functional as F

FILE = "transitions36.pt"
FORMAT = "role-cv-bank-index-v1"
RADIUS = 14


def pair(c, v):
    # Japanese CTC vocabulary. Ignore silence, unknowns and closure-only events.
    return 11 <= c < 46 and c not in (28, 29) and 4 <= v <= 10


def index_rows(rows, bank):
    """Index the existing role units by weak labels, never validation or raw audio."""
    tables = defaultdict(list)
    offset = 0
    for row in rows:
        if row["split"] != "train":
            continue
        c = row["c"]
        n = len(row["f"])
        end = offset + len(c)
        if not torch.equal(bank[offset:end, 768:], c.to(bank)):
            raise ValueError("音节索引与当前角色检索库不匹配")
        # Same nearest mapping as the RVC input.
        mapping = torch.arange(n) * len(c) // n + offset
        offset = end
        logits = row.get("logits")
        if logits is None:
            continue
        confidence, labels = logits.float().softmax(-1).max(-1)
        peaks = torch.where((labels >= 4) & (labels != F.pad(labels[:-1], (1, 0))))[
            0
        ].tolist()
        for a, b in zip(peaks, peaks[1:]):
            key = int(labels[a]), int(labels[b])
            j = 2 * a + 1
            if (
                pair(*key)
                and b - a <= 5
                and min(confidence[a], confidence[b]) > 0.45
                and RADIUS <= j < n - RADIUS
            ):
                tables[key].append(mapping[j - RADIUS : j + RADIUS + 1])
    if offset != len(bank):
        raise ValueError("音节索引与当前角色检索库长度不一致")
    return {key: torch.stack(data) for key, data in tables.items()}


def build(folder, bundle, digest, bank):
    path = bundle / FILE
    if path.exists():
        raise FileExistsError(path)
    rows = (
        torch.load(p, map_location="cpu", weights_only=True)
        for p in sorted(folder.glob("*.pt"))
    )
    tables = index_rows(rows, bank)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(format=FORMAT, checkpoint_sha256=digest, tables=tables), tmp)
    tmp.replace(path)
    return sum(map(len, tables.values()))


def load(bundle, digest, bank):
    path = bundle / FILE
    if not path.is_file():
        return {}
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT or data.get("checkpoint_sha256") != digest:
        raise ValueError("音节索引与当前角色包不匹配")
    tables = data["tables"]
    for key, ids in tables.items():
        if (
            not pair(*key)
            or ids.dtype != torch.long
            or ids.ndim != 2
            or ids.shape[1] != 2 * RADIUS + 1
            or not len(ids)
            or ids.min() < 0
            or ids.max() >= len(bank)
        ):
            raise ValueError("角色音节索引无效")
    return {k: v.to(bank.device) for k, v in tables.items()}


def events(lyrics, observed, valid):
    """Keep a weak attack if the neighbouring vowel and the phrase support it."""
    guide = lyrics if lyrics is not None else observed
    peaks = torch.where(guide[:, 3] >= 4)[0].tolist()
    items = []
    for i, (a, b) in enumerate(zip(peaks, peaks[1:])):
        key = int(guide[a, 3]), int(guide[b, 3])
        if not pair(*key) or b - a > 10 or not valid[a : b + 1].all():
            continue
        c, v = float(guide[a, 1]), float(guide[b, 1])
        if lyrics is None:
            if min(c, v) < 0.23:
                continue
        else:
            if c < 0.05 or v < 0.15 or max(c, v) < 0.5:
                continue
            if min(c, v) < 0.25:
                # An isolated uncertain syllable must not reopen a quiet word ending.
                neighbours = peaks[max(0, i - 2) : i] + peaks[i + 2 : i + 4]
                if not any(
                    abs(j - a) <= 35
                    and guide[j, 1] >= 0.5
                    and valid[min(a, j) : max(b, j) + 1].all()
                    and (guide[min(a, j) : max(b, j) + 1, 0] >= 4).all()
                    for j in neighbours
                ):
                    continue
        items.append((a, key))
    return items


def retrieve(predicted, centre, bank, tables, items, start, active):
    """Query full trajectories with V3.6 codes projected into the role unit space."""
    n = predicted.size(1)
    total = predicted.new_zeros(1, n, 1)
    result = torch.zeros_like(predicted)
    t = torch.arange(-RADIUS, RADIUS + 1, device=predicted.device)
    taper = ((13 - (t + 1).abs()) / 6).clamp(0, 1)[None, :, None]
    for time, key in items:
        j = time - start
        if key not in tables or j < RADIUS or j + RADIUS >= n:
            continue
        sl = slice(j - RADIUS, j + RADIUS + 1)
        choices = bank[tables[key], 768:]
        score = F.cosine_similarity(
            predicted[:, sl] - centre, choices - centre, dim=-1
        )[:, ::2].mean(-1)
        values, ix = score.topk(min(4, len(score)))
        transition = (choices[ix] * (values / 0.09).softmax(0)[:, None, None]).sum(0)
        result[:, sl] += transition[None] * taper
        total[:, sl] += taper
    return result / total.clamp_min(1e-4), total.clamp_max(1) * active.reshape(1, n, 1)
