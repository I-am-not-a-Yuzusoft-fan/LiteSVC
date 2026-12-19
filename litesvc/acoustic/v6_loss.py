"""Waveform and lyric supervision for V6."""

import torch
from torch.nn import functional as F


def mean_weighted(x, w):
    return (x * w).sum() / w.sum().clamp_min(1)


def classification(logits, guide):
    ce = F.cross_entropy(
        logits.transpose(1, 2), guide[:, :, 0].long(), reduction="none"
    )
    return mean_weighted(ce, guide[:, :, 1]) * guide[:, :, 1].amax().detach()


def sequence(logits, guide):
    # One target per aligned token centre, not per frame. Preserve doubled vowels.
    centres = guide[:, :, 3].long()
    lengths = (centres > 0).sum(1)
    active = lengths > 0
    if not active.any():
        return logits.sum() * 0
    logits = logits[active]
    labels = centres[active]
    target = labels[labels > 0]
    n = lengths[active]
    cost = F.ctc_loss(
        logits.log_softmax(-1).transpose(0, 1),
        target,
        torch.full_like(n, logits.shape[1]),
        n,
        blank=0,
        reduction="none",
    )
    quality = mean_per_row(guide[active, :, 1], (labels > 0).float())
    return (cost / n * quality).mean()


def mean_per_row(x, weight):
    return (x * weight).sum(1) / weight.sum(1).clamp_min(1)


def phone_edges(fake, real, guide):
    """Recover short phone events from waveform readback despite small CTC shifts."""
    ids = guide[:, :, 3].long()
    centres = (ids >= 4) & (ids < 46)

    def support(logits):
        prob = logits.softmax(-1).transpose(1, 2)
        return (
            F.max_pool1d(prob, 5, 1, 2)
            .transpose(1, 2)
            .gather(2, ids[..., None])
            .squeeze(-1)
        )

    target = support(real.detach())
    predicted = support(fake)
    # First/last token after a pause and short consonants have few frames.
    v = centres.float()
    nearby = F.pad(v, (12, 12)).unfold(1, 25, 1)
    ends = (nearby[:, :, :12].sum(2) == 0) | (nearby[:, :, 13:].sum(2) == 0)
    confidence = guide[:, :, 1] * centres * target
    weight = confidence * (1 + ends.float() + (ids >= 11).float())
    return mean_weighted(F.relu(target - predicted).square(), weight)


def adversary(critic, real, fake, guide, *, rival=None):
    ids = guide[:, :, 0].long()
    weight = guide[:, :, 1]
    wrong = ids.roll(max(1, ids.shape[1] // 3), 1) if rival is None else rival
    positive = F.relu(1 - critic(real, ids))
    generated = F.relu(1 + critic(fake.detach(), ids))
    mismatch = F.relu(1 + critic(real, wrong))
    return mean_weighted(positive + generated, weight) + 0.5 * mean_weighted(
        mismatch, weight * (wrong != ids) * (wrong > 0)
    )


def pitch_offset(wave, f):
    """Local soft periodicity peak, in semitones relative to the reference F0."""
    frames = F.pad(wave, (800, 400)).unfold(1, 1600, 400)
    frames = frames - frames.mean(-1, keepdim=True)
    spec = torch.fft.rfft(frames, n=2048)
    ac = torch.fft.irfft(spec.abs().square(), n=2048)
    offsets = torch.linspace(-2, 2, 41, device=f.device)
    lag = (40000 / f.clamp(100, 1100)).unsqueeze(-1) * torch.exp2(-offsets / 12)
    i = lag.long()
    corr = torch.lerp(ac.gather(-1, i), ac.gather(-1, i + 1), lag - i)
    corr = corr / (ac[:, :, :1] + 1e-4)
    return ((32 * corr).softmax(-1) * offsets).sum(-1)


def dynamics_loss(wave, target, f, dynamics):
    # Restrict the differentiable proxy to periodic regions, never across silence.
    mask = ((f >= 100) & (f <= 1100)).float() * dynamics[:, :, 4].clamp(0, 1)
    err = pitch_offset(wave, f) - pitch_offset(target, f)
    pitch = mean_weighted(err.abs(), mask)
    for k in (1, 2):
        err = err.diff(dim=1)
        mask = torch.minimum(mask[:, 1:], mask[:, :-1])
        pitch = pitch + mean_weighted(err.abs(), mask) / (2**k)

    def energy(x):
        rms = x.reshape(len(x), -1, 400).square().mean(-1)
        return 0.5 * (F.avg_pool1d(rms[:, None], 5, 1, 2)[:, 0] + 1e-6).log()

    diff = energy(wave) - energy(target)
    return pitch, diff.abs().mean() + 0.5 * diff.diff(dim=1).abs().mean()
