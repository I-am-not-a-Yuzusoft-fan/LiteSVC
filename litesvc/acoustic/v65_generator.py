"""V6.5. Time-local consonant synthesis inside the role's RVC v2 NSF generator."""

import torch
from torch import nn
from torch.nn import functional as F

from .v6_loss import mean_weighted
from .v6_lyrics import VOCAB
from .v64_phone import N, STOP

FORMAT = "rvc-onset-v1"


def consonants(ids):
    return (ids >= VOCAB["k"]) & (ids < STOP)


def envelope(guide):
    """100 Hz, tapered around actual emissions. Never sustain a consonant over a rest."""
    ids, confidence = guide[..., 0], guide[..., 1]
    offset = guide[..., 5] * torch.exp(guide[..., 4] * 4.5)
    weight = (confidence / 0.30).clamp(0, 1) * consonants(ids)
    weight = weight * (1 - (offset.abs() / 7).square()).clamp_min(0)
    return F.avg_pool1d(weight[:, None], 3, 1, 1) * (confidence[:, None] > 0)


def prior(carrier, units, f):
    from .v6_decode import coarse

    lengths = torch.full((len(f),), f.shape[1], dtype=torch.long, device=f.device)
    return carrier.model.enc_p(units, coarse(f), lengths)


class FrameNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.transpose(1, 2)).transpose(1, 2)


class ConsonantGenerator(nn.Module):
    """Separate, bounded corrections for the phonetic prior and two synthesis rates."""

    def __init__(self):
        super().__init__()
        self.label = nn.Embedding(N, 96, padding_idx=0)
        self.acoustic = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 96))
        self.front = nn.Conv1d(196, 192, 3, padding=1)
        self.context = nn.ModuleList(
            nn.Sequential(
                FrameNorm(192),
                nn.SiLU(),
                nn.Conv1d(192, 192, 5, padding=2 * d, dilation=d, groups=192),
                nn.Conv1d(192, 192, 1),
            )
            for d in (1, 2, 4)
        )
        self.norm = nn.LayerNorm(192)
        self.location = nn.Conv1d(192, 192, 1)
        self.noise = nn.Conv1d(192, 1, 1)
        self.pre = nn.Conv1d(192, 512, 1)
        self.release = nn.Sequential(
            nn.Conv1d(192, 96, 1), nn.SiLU(), nn.Conv1d(96, 256, 3, padding=1)
        )
        # Exact bypass at initialization. No role-specific assumptions.
        for layer in (self.location, self.noise, self.pre, self.release[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, mean, guide, strength=1.0):
        if guide.shape[-1] != 6 + N or guide.shape[:2] != (mean.size(0), mean.size(2)):
            raise ValueError("V6.5 requires an aligned 100 Hz phone guide")
        gate = envelope(guide) * strength
        ids = guide[..., 0].long()
        valid = (guide[..., 1:2] > 0).float()
        text = self.label(ids) * valid
        features = self.acoustic(mean.transpose(1, 2))
        timing = guide[..., [1, 2, 4, 5]] * valid
        h = self.front(torch.cat([text, features, timing], -1).transpose(1, 2))
        for layer in self.context:
            h = h + layer(h)
        h = self.norm(h.transpose(1, 2)).transpose(1, 2)
        loc = mean + 0.18 * gate * self.location(h).tanh()
        return loc, h, gate

    def render(self, carrier, units, f, guide, strength=1.0):
        """Follow exported infer() including its noise draw, speaker ID and F0 clock."""
        m = carrier.model
        g = m.emb_g(torch.zeros(len(f), dtype=torch.long, device=f.device)).unsqueeze(
            -1
        )
        mean, logs, mask = prior(carrier, units, f)
        loc, h, gate = self(mean, guide, strength)
        noise = torch.exp(logs) * torch.randn_like(mean) * 0.66666
        noise = noise * (1 + 0.25 * gate * self.noise(h).tanh())
        z = m.flow((loc + noise) * mask, mask, g=g, reverse=True) * mask
        dec = m.dec
        source = dec.m_source(f, dec.upp)[0].transpose(1, 2)
        x = dec.conv_pre(z) + dec.cond(g)
        x = x + 1.25 * gate * self.pre(h).tanh()
        blocks = iter(dec.resblocks.children())
        for i, (up, excitation) in enumerate(
            zip(dec.ups.children(), dec.noise_convs.children(), strict=True)
        ):
            x = up(F.leaky_relu(x, dec.lrelu_slope)) + excitation(source)
            if i == 0:
                # Learn a transient at the first upsampling rate without copying the source wave.
                high = F.interpolate(
                    h, size=x.shape[-1], mode="linear", align_corners=False
                )
                active = F.interpolate(
                    gate, size=x.shape[-1], mode="linear", align_corners=False
                )
                x = x + 0.45 * active * self.release(high).tanh()
            residual = next(blocks)(x)
            for _ in range(1, dec.num_kernels):
                residual = residual + next(blocks)(x)
            x = residual / dec.num_kernels
        wave = torch.tanh(dec.conv_post(F.leaky_relu(x)))[:, 0]
        return wave, loc


def recovery(loc, target, guide):
    """Use the role's clean RVC prior as teacher, including frame-to-frame changes."""
    error = F.smooth_l1_loss(10 * loc, 10 * target, reduction="none").mean(1)
    movement = F.smooth_l1_loss(
        20 * loc.diff(dim=2), 20 * target.diff(dim=2), reduction="none"
    ).mean(1)
    w = envelope(guide)[:, 0]
    return mean_weighted(error, w) + 0.5 * mean_weighted(
        movement, torch.maximum(w[:, 1:], w[:, :-1])
    )


def transient(wave, target, guide, window):
    """2.5 ms hop. Penalize missing closures, release bursts and high-band timing."""

    def bands(x):
        mag = torch.stft(x, 512, 100, window=window, return_complex=True).abs()[
            :, :, :-1
        ]
        # Low frequencies preserve closure versus voicing. Resolve frication separately.
        return torch.stack(
            [
                (mag[:, a:b].square().mean(1) + 1e-5).log() * 0.5
                for a, b in (
                    (1, 8),
                    (8, 19),
                    (19, 37),
                    (37, 64),
                    (64, 105),
                    (105, 167),
                    (167, 224),
                )
            ],
            dim=1,
        )

    delta = bands(wave) - bands(target)
    w = F.interpolate(
        envelope(guide), size=delta.shape[-1], mode="linear", align_corners=False
    )[:, 0]
    return mean_weighted(delta.abs().mean(1), w) + 0.55 * mean_weighted(
        delta.diff(dim=2).abs().mean(1), w[:, 1:]
    )


class LocalReader(nn.Module):
    """A short receptive field prevents predicting consonants from a distant lyric."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(160, 192, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(192, 192, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(192, 128, 3, padding=1),
            nn.SiLU(),
            nn.Conv1d(128, N, 1),
        )

    def forward(self, mel):
        slopes = F.pad(mel.diff(dim=1), (0, 0, 1, 0))
        x = torch.cat((mel - mel.mean(-1, keepdim=True), slopes), dim=-1)
        return self.network(x.transpose(1, 2)).transpose(1, 2)

    def fit_loss(self, mel, guide):
        ids = guide[..., 3].long()
        w = guide[..., 1] * consonants(ids)
        loss = F.cross_entropy(self(mel).transpose(1, 2), ids, reduction="none")
        return mean_weighted(loss, w)

    def readback(self, fake, real, guide):
        ids = guide[..., 3].long()
        with torch.no_grad():
            teacher = self(real).softmax(-1)
            evidence = teacher.gather(-1, ids[..., None]).squeeze(-1)
            w = guide[..., 1] * consonants(ids) * evidence
        generated = self(fake)
        # Anchor the class as well as the confusion distribution to the real take.
        cost = F.cross_entropy(generated.transpose(1, 2), ids, reduction="none")
        match = F.kl_div(generated.log_softmax(-1), teacher, reduction="none").sum(-1)
        return mean_weighted(0.5 * cost + 0.5 * match, w)
