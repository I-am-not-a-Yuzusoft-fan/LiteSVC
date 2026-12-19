"""Character-local ContentVec reconstruction for the V6 RVC prior."""

import torch
from torch import nn
from torch.nn import functional as F


FORMAT = "role-contentvec-v1"


def keys(c):
    """Remove a clip-wide channel offset without mixing values across recordings."""
    return F.normalize(c.float() - c.float().mean(-2, keepdim=True), dim=-1)


def dictionary(rows):
    # Each recording gets its own centering, including at inference.
    return torch.cat([torch.cat([keys(c), c.float()], -1) for c in rows])


def align(c, f, bank, skip=None):
    """Lookup by normalized direction. Only values from this character reach RVC."""
    query = keys(c)
    k, v = bank.float().split(768, dim=-1)
    matches = []
    for block in query.split(192):
        scores = block @ k.T
        if skip is not None:
            scores[:, skip] = -torch.inf
        sim, ix = scores.topk(min(8, len(k)))
        if not torch.isfinite(sim[:, 0]).all():
            raise ValueError("No independent ContentVec neighbours")
        matches.append(((sim / 0.08).softmax(-1).unsqueeze(-1) * v[ix]).sum(1))
    frames = torch.cat((query, torch.cat(matches), c.float()), dim=-1)
    return F.interpolate(frames.T[None], size=len(f), mode="nearest")[0].T.chunk(3, 1)


class RoleUnits(nn.Module):
    """Decode a phonetic bottleneck back to the current character's 768-D space."""

    def __init__(self):
        super().__init__()
        self.register_buffer("centre", torch.zeros(768))
        self.register_buffer("scale", torch.ones(768))
        self.project = nn.Sequential(
            nn.LayerNorm(128), nn.Linear(128, 512), nn.SiLU(), nn.Linear(512, 768)
        )
        self.gate = nn.Linear(128, 1)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.gate.bias)

    @torch.no_grad()
    def calibrate(self, bank):
        scale, centre = torch.std_mean(bank[:, 768:].float(), dim=0, correction=0)
        self.centre.copy_(centre)
        self.scale.copy_(scale.clamp_min(0.01))

    def forward(self, local, h, ref, f, edge, retrieval):
        predicted = self.project(local) * self.scale + self.centre
        # Only the predicted units and target exemplars are decoder inputs.
        # Keep short closures and consonants under the phonetic network's control.
        gain = (0.12 + 0.76 * (f > 0).float()) * (1 - 0.8 * edge)
        gain = gain[..., None] * self.gate(h).sigmoid() * retrieval
        return torch.lerp(predicted, ref, gain), predicted

    def supervision(self, predicted, target):
        a = (predicted - self.centre) / self.scale
        b = (target - self.centre) / self.scale
        return (
            F.smooth_l1_loss(a, b)
            + 0.5 * (1 - F.cosine_similarity(a, b, dim=-1)).mean()
            + 0.25 * F.smooth_l1_loss(a.diff(dim=1), b.diff(dim=1))
        )
