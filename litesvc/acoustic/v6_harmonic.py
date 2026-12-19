"""F0-conditioned worst-patch adversary for the V6 40 kHz waveform."""

import torch
from torch import nn
from torch.nn import functional as F


def mask(f0, confidence, bins):
    """Nearest positive partial in Hz. Reject unreliable and unvoiced frames."""
    valid = torch.isfinite(f0) & (f0 >= 50) & (f0 <= 1100) & (confidence >= 0.2)
    pitch = torch.where(valid, f0, 1.0).unsqueeze(-1)
    orders = (bins / pitch).round().clamp(1, 48)
    width = (pitch * 0.08).clamp(22, 48)
    weight = torch.exp(-0.5 * ((bins - orders * pitch) / width).square())
    return weight * valid.unsqueeze(-1), valid


class HarmonicCritic(nn.Module):
    """MinFlow-SVC §2.4 adapted to a linear STFT, with inter-harmonic context."""

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(2048))
        self.register_buffer("bins", torch.arange(768) * (40000 / 2048))
        self.patch = nn.Sequential(
            nn.Conv2d(2, 16, (3, 9), stride=(1, 4), padding=(1, 4)),
            nn.LeakyReLU(0.2),
            nn.Conv2d(16, 32, (3, 7), stride=(1, 4), padding=(1, 3)),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, (3, 5), stride=(1, 4), padding=(1, 2)),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 1, (3, 12), padding=(1, 0)),
        )

    def spectrum(self, audio):
        # 10 ms clock, identical to prosody. No absolute source phase as a label.
        z = torch.stft(audio, 2048, 400, window=self.window, return_complex=True)
        return z[:, : len(self.bins), :-1].abs().transpose(1, 2)

    def forward(self, magnitude, weight, valid):
        x = magnitude.log1p()
        features = torch.stack([x * weight, x * (1 - weight)], 1)
        scores = self.patch(features).flatten(1)
        return scores.masked_fill(~valid, torch.inf).amin(dim=1)[valid.any(1)]

    def update(self, optimizer, real, fake, f0, confidence):
        weight, valid = mask(f0, confidence, self.bins)
        # All nine frames in the receptive field must contain reliable lead F0.
        valid = F.avg_pool1d(valid.float()[:, None], 9, 1, 4)[:, 0] == 1
        if not valid.any():
            return fake.sum() * 0
        target = self.spectrum(real.detach())
        pred = self.spectrum(fake)
        # A synthetic second voice adds off-grid partials. Keep the lead F0 label.
        ratio = torch.empty(len(real), 1, 1, device=real.device).uniform_(1.16, 1.34)
        pos = (torch.arange(len(self.bins), device=real.device) / ratio).long()
        mixture = target + 0.35 * target.gather(2, pos.expand_as(target))
        self.requires_grad_(True)
        optimizer.zero_grad(set_to_none=True)
        positive = self(target, weight, valid)
        generated = self(pred.detach(), weight, valid)
        competing = self(mixture, weight, valid)
        d = (positive - 1).square().mean() + 0.5 * (
            generated.square().mean() + competing.square().mean()
        )
        d.backward()
        nn.utils.clip_grad_norm_(self.parameters(), 5, error_if_nonfinite=True)
        optimizer.step()
        self.requires_grad_(False)
        return (self(pred, weight, valid) - 1).square().mean()
