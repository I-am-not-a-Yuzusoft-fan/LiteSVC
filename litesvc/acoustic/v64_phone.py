"""V6.4. Role-local pronunciation conditioning at both sides of the bottleneck."""

import torch
from torch import nn
from torch.nn import functional as F

from .v6_lyrics import SYMBOLS, VOCAB
from .v6_loss import mean_weighted

FORMAT = "role-phone-film-v1"
N = len(SYMBOLS)
STOP = VOCAB["pau"]


def condition(guide, logits):
    """Expand CTC emissions once, before slicing. Preserve explicit gaps and repeats."""
    n = len(guide)
    out = guide.new_zeros(n, 6 + N)
    out[:, :4] = guide
    peaks = torch.where(guide[:, 3] >= 4)[0]
    if not len(peaks):
        out[:, 1] = 0
        return out
    t = torch.arange(n, device=guide.device)
    cuts = (peaks[1:] + peaks[:-1]) // 2
    at = torch.searchsorted(cuts, t)
    mid = peaks[at]
    # A long silent interval is not evidence for an equally long vowel.
    begin = torch.cat([t[:1], cuts + 1])[at].maximum(mid - 44)
    end = torch.cat([cuts + 1, t[-1:] + 1])[at].minimum(mid + 45)
    width = (end - begin).float()
    out[:, 4] = width.log() / 4.5
    out[:, 5] = ((t - mid) / width).clamp(-1, 1)
    if logits is not None and len(logits):
        z = torch.as_tensor(logits, device=guide.device).float()
        # CTC blanks are duration markers. Use evidence at the event itself.
        post = z[(peaks // 2).clamp_max(len(z) - 1), 4:STOP].softmax(-1)
        out[:, 10 : 6 + STOP] = post[at]
    ids = guide[:, 0]
    valid = (ids >= 4) & (ids < STOP) & (t >= begin) & (t < end)
    out[:, 1] *= valid
    out[:, 4:] *= out[:, 1:2] > 0
    return out


class PhoneAdapter(nn.Module):
    """Four local heads attend from fused Whisper/ContentVec to aligned PPGs."""

    def __init__(self):
        super().__init__()
        self.phone = nn.Linear(N, 128, bias=False)
        self.timing = nn.Linear(3, 128)
        self.query = nn.Sequential(nn.LayerNorm(128), nn.Linear(128, 128))
        self.kv = nn.Linear(128, 256)
        self.fuse = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.LayerNorm(128))
        self.before = nn.Linear(128, 256)
        self.after = nn.Linear(128, 1536)
        self.duration = nn.Linear(128, 2)
        self.register_buffer("centroids", torch.zeros(N, 768))
        for layer in (self.before, self.after):
            nn.init.normal_(layer.weight, std=0.006)
            nn.init.zeros_(layer.bias)

    @torch.no_grad()
    def calibrate(self, rows, role):
        """Only real training events contribute. Shrink rare phones to the role mean."""
        sums = torch.zeros(N, 768)
        mass = torch.zeros(N)
        for row in rows:
            guide, target = row[6], row[5].float()
            ids = guide[:, 3].long()
            weight = (guide[:, 1] / 0.3).clamp_max(1) * (ids >= 4) * (ids < STOP)
            sums.index_add_(0, ids, target * weight[:, None])
            mass.index_add_(0, ids, weight)
        x = (sums - mass[:, None] * role.centre.cpu()) / (mass[:, None] + 6)
        self.centroids.copy_((x / role.scale.cpu()).clamp(-3, 3))

    def forward(self, content, guide, strength):
        if guide.shape[-1] != 6 + N:
            raise ValueError("V6.4 requires an expanded phoneme guide")
        b, t = content.shape[:2]
        ids = guide[..., 0].long()
        weight = guide[..., 1:2].clamp(0, 1)
        gain = (weight / 0.36).clamp_max(1) * (0.8 + 0.2 * weight)
        if self.training:
            # Entire examples fall back to the unconditioned acoustic path.
            gain = gain * (torch.rand(b, 1, 1, device=content.device) >= 0.15)
        gain = gain * strength
        pp = guide[..., 6:]
        # A human guide can override a competing recognizer posterior.
        label = F.one_hot(ids, N).to(content)
        mix = 0.4 * (1 - weight) * (pp.sum(-1, keepdim=True) > 0)
        distribution = torch.lerp(label, pp, mix)
        encoded = self.phone(distribution) + self.timing(guide[..., [2, 4, 5]])
        mask = gain > 0
        encoded = encoded * mask
        q = self.query(content).view(b, t, 4, 1, 32)
        k, v = self.kv(encoded).chunk(2, -1)

        def window(x):
            view = F.pad(x, (0, 0, 4, 4)).unfold(1, 9, 1)
            return view.reshape(b, t, 4, 32, 9)

        scores = (q @ window(k)) / (32**0.5)
        ok = F.pad(mask.squeeze(-1), (4, 4)).unfold(1, 9, 1)
        weights = scores.masked_fill(~ok[:, :, None, None], -1e4).softmax(-1)
        attended = (weights @ window(v).transpose(-1, -2)).reshape(b, t, 128)
        z = self.fuse(torch.cat((encoded, attended), dim=-1))
        scale, bias = self.before(z).chunk(2, -1)
        content = content + gain * (0.25 * scale.tanh() * content + 0.45 * bias.tanh())
        return content, (gain, z, distribution)

    def modulate(self, units, role, signals):
        gain, z, post = signals
        scale, bias = self.after(z).chunk(2, -1)
        change = 0.16 * scale.tanh() * (units - role.centre)
        offset = 0.32 * bias.tanh() + 0.22 * (post @ self.centroids)
        return units + gain * (change + role.scale * offset)

    def supervision(self, content, units, clean, role, guide):
        # Predict timing from unguided context. Do not regress a copied duration.
        timing = F.smooth_l1_loss(
            self.duration(content), guide[..., 4:6], reduction="none"
        )
        weight = guide[..., 1] * (1 + (guide[..., 0] >= 11).float())
        cost = mean_weighted(timing.mean(-1), weight)

        def scores(x):
            x = F.normalize((x - role.centre) / role.scale, dim=-1)
            return x @ F.normalize(self.centroids, dim=-1).T

        real, predicted = scores(clean), scores(units)
        # Anchor discriminative directions to the real role even on ambiguous labels.
        evidence = F.smooth_l1_loss(predicted * 4, real * 4, reduction="none")
        return (
            cost
            + mean_weighted(evidence.mean(-1), weight)
            + margin(predicted, real, guide, 0.12)
        )


def competitor(logits, guide):
    """Strongest rival among other spoken phones for each observed label."""
    true = guide[..., 0].long()
    allowed = torch.arange(N, device=logits.device)
    keep = (allowed >= 4) & (allowed < STOP) & (allowed != true[..., None])
    return logits.detach().masked_fill(~keep, -torch.inf).argmax(-1)


def margin(fake, real, guide, limit=1.0):
    """Do not penalize a difference the real recording cannot resolve."""
    true = guide[..., 0].long()
    other = competitor(fake, guide)

    def gap(x):
        return (x.gather(-1, true[..., None]) - x.gather(-1, other[..., None])).squeeze(
            -1
        )

    goal = gap(real.detach()).clamp(0, limit)
    weights = guide[..., 1] * (guide[..., 3] >= 4) * (goal > 0)
    return mean_weighted(F.relu(goal - gap(fake)), weights)
