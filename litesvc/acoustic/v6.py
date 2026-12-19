"""V6: explicit pronunciation, pitch dynamics and energy before NSF synthesis."""

import torch
from torch import nn
from torch.nn import functional as F
from .v6_lyrics import SYMBOLS


def phone_pool(x, edge, radius=4):
    """Attenuate a neighbour by the probability of crossing no boundary."""
    # edge[t] is the probability of a cut immediately before t.
    total = x
    count = torch.ones_like(edge)
    left = right = count
    for step in range(1, min(radius + 1, x.shape[1])):
        left = left * F.pad(edge[:, 1 : x.size(1) - step + 1].neg() + 1, (step, 0))
        right = right * F.pad(1 - edge[:, step:], (0, step))
        total = total + left.unsqueeze(-1) * F.pad(x[:, :-step], (0, 0, step, 0))
        total = total + right.unsqueeze(-1) * F.pad(x[:, step:], (0, 0, 0, step))
        count = count + left + right
    return total / count.unsqueeze(-1)


class Fusion(nn.Module):
    def __init__(self):
        super().__init__()
        self.vec = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128))
        self.whisper = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, 128))
        self.mix = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.LayerNorm(128))
        self.boundary = nn.Sequential(
            nn.Conv1d(128, 64, 5, padding=2), nn.SiLU(), nn.Conv1d(64, 1, 3, padding=1)
        )
        self.residual = nn.Sequential(
            nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 768)
        )
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)
        self.mel = nn.Linear(128, 80)


def prosody(f, confidence, audio):
    """100 Hz controls from mono 44.1 kHz audio. No derivative across a rest."""
    voiced = f > 0
    pitch = torch.log2(f.clamp_min(1) / 330) * voiced
    delta = F.pad(pitch.diff(), (1, 0)) * voiced * F.pad(voiced[:-1], (1, 0))
    acc = F.pad(delta.diff(), (1, 0)) * voiced * F.pad(voiced[:-1], (1, 0))
    power = audio[: len(f) * 441].reshape(-1, 441).square().mean(-1)
    log_rms = 0.5 * (power + 1e-8).log()
    relative = log_rms - log_rms.max()
    return torch.stack(
        (
            pitch,
            (12 * delta).clamp(-3, 3),
            (12 * acc).clamp(-3, 3),
            voiced.float(),
            confidence,
            relative.clamp(-7, 0) / 3,
            F.pad(relative.diff(), (1, 0)).clamp(-2, 2),
        ),
        dim=1,
    )


class Dynamics(nn.Module):
    """Independent temporal streams for pitch and intensity."""

    def __init__(self, inputs):
        super().__init__()
        self.input = nn.Linear(inputs, 64)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(64, 64, 5, padding=2 * d, dilation=d, groups=64),
                nn.SiLU(),
                nn.Conv1d(64, 64, 1),
            )
            for d in (1, 4, 16, 32)
        )
        self.norm = nn.LayerNorm(64)

    def forward(self, x):
        z = self.input(x).transpose(1, 2)
        for block in self.blocks:
            z = z + block(z)
        return self.norm(z.transpose(1, 2))


class Singer(Fusion):
    def __init__(self, *, role_content=False):
        super().__init__()
        if role_content:
            from .v6_content import RoleUnits

            self.role_units = RoleUnits()
        self.pitch = Dynamics(5)
        self.energy = Dynamics(2)
        self.context = nn.GRU(128, 64, batch_first=True, bidirectional=True)
        self.phone = nn.Linear(128, len(SYMBOLS))
        self.embedding = nn.Embedding(len(SYMBOLS), 128, padding_idx=0)
        self.affine = nn.Linear(128, 256)
        self.mix_norm = nn.LayerNorm(128)
        self.contour = nn.Linear(128, 3)

    def forward(
        self,
        c,
        w,
        ref,
        f,
        dynamics,
        guide=None,
        *,
        return_content=False,
        retrieval=1.0,
        protection=None,
        phone_strength=1.0,
        return_context=False,
    ):
        if hasattr(self, "role_units") and self.training:
            # Clip-constant perturbations cannot create spurious phone boundaries.
            gain = torch.randn_like(c[:, :1]) * 0.12 + 1
            c = c * F.dropout(gain, p=0.08, training=True)
        local = self.mix(torch.cat((self.vec(c), self.whisper(w)), -1))
        context, _ = self.context(local)
        content = h = local + context
        phone = self.phone(h)
        edge = self.boundary(h.transpose(1, 2)).squeeze(1)
        prob = edge.sigmoid()
        acoustic_context = content
        signals = None
        if hasattr(self, "articulation") and guide is not None:
            content, signals = self.articulation(content, guide, phone_strength)
            h = content
        embedding = phone.softmax(-1) @ self.embedding.weight
        if guide is not None:
            # Transcript dropout during training makes text-free conversion possible.
            confidence = guide[:, :, 1]
            if self.training:
                confidence = confidence * (
                    torch.rand(len(c), 1, device=c.device) < 0.45
                )
            embedding = torch.lerp(
                embedding,
                self.embedding(guide[:, :, 0].long()),
                confidence.unsqueeze(-1),
            )
            prob = torch.lerp(prob, guide[:, :, 2], confidence)
        if protection is not None:
            # A boundary shared by the two input views cannot be pooled away.
            prob = torch.maximum(prob, protection * 0.88)
            retrieval = retrieval * (1 - 0.75 * protection[..., None])
        pooled = phone_pool(h, prob)
        h = torch.lerp(h, pooled, 0.65 * (1 - prob[:, :, None])) + 0.3 * embedding
        control = torch.cat(
            (self.pitch(dynamics[:, :, :5]), self.energy(dynamics[:, :, 5:])), dim=-1
        )
        scale, shift = self.affine(control).chunk(2, -1)
        h = self.mix_norm(h * (1 + 0.25 * scale.tanh()) + 0.35 * shift)
        if hasattr(self, "role_units"):
            units, content = self.role_units(content, h, ref, f, prob, retrieval)
            units = units + 0.35 * self.role_units.scale * self.residual(h).tanh()
            if signals is not None:
                units = self.articulation.modulate(units, self.role_units, signals)
        else:
            strength = (0.22 + 0.33 * (f > 0).float()) * (1 - 0.45 * prob)
            if getattr(self, "protect_onsets", False):
                strength = strength * (0.12 + 0.65 * (f > 0).float()) * (1 - 0.8 * prob)
            units = torch.lerp(c, ref, strength.unsqueeze(-1))
            units = (
                units
                + 0.35
                * c.square().mean(-1, keepdim=True).sqrt()
                * self.residual(h).tanh()
            )
        outputs = units, edge, self.mel(h), phone, self.contour(h)
        if return_context:
            return *outputs, content, acoustic_context
        return (*outputs, content) if return_content else outputs


class Reader(nn.Module):
    """Differentiable CTC reader trained on train-split real mel, then frozen."""

    def __init__(self):
        super().__init__()
        self.front = nn.Sequential(
            nn.Conv1d(80, 128, 5, padding=2),
            nn.SiLU(),
            nn.Conv1d(128, 128, 3, padding=1),
            nn.SiLU(),
        )
        self.encoder = nn.GRU(128, 96, batch_first=True, bidirectional=True)
        self.out = nn.Linear(192, len(SYMBOLS))

    def forward(self, mel):
        h = self.front(mel.transpose(1, 2)).transpose(1, 2)
        return self.out(self.encoder(h)[0])


class PhoneCritic(nn.Module):
    """Patch discriminator with a projection onto aligned phone embeddings."""

    def __init__(self):
        super().__init__()
        self.audio = nn.Sequential(
            nn.Conv1d(80, 96, 5, padding=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(96, 96, 5, padding=4, dilation=2),
            nn.LeakyReLU(0.2),
            nn.Conv1d(96, 64, 3, padding=1),
        )
        self.emb = nn.Embedding(len(SYMBOLS), 64, padding_idx=0)
        self.real = nn.Linear(64, 1)

    def forward(self, mel, ids):
        h = self.audio(mel.transpose(1, 2)).transpose(1, 2)
        return self.real(h).squeeze(-1) + (h * self.emb(ids)).sum(-1) / 8
