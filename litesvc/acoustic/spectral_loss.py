"""Mel and multi-resolution waveform losses for character training."""

import torch
import torchaudio
from torch.nn import functional as F


class SpectralLoss:
    def __init__(self, device):
        self.windows = {
            n: torch.hann_window(n, device=device) for n in (512, 1024, 2048)
        }
        self.fb = torchaudio.functional.melscale_fbanks(
            513, 60, 18000, 80, 40000, mel_scale="slaney"
        ).to(device)

    def spec(self, y, n):
        return torch.stft(
            y,
            n,
            400 if n == 1024 else n // 4,
            window=self.windows[n],
            return_complex=True,
        ).abs()

    def logmel(self, y):
        return ((self.spec(y, 1024).transpose(1, 2)[:, :-1] @ self.fb) + 0.01).log()

    def waveform(self, generated, target):
        # Exclude the crop margins where the decoder has no context.
        y = generated[:, 1600:-1600]
        t = target[:, 1600:-1600]
        a, b = self.logmel(y), self.logmel(t)
        mel = F.l1_loss(a, b)
        delta = F.l1_loss(a.diff(dim=1), b.diff(dim=1))
        spectral = mel.new_zeros(())
        for n in self.windows:
            x, z = self.spec(y, n), self.spec(t, n)
            convergence = (x - z).norm(dim=(1, 2)) / (z.norm(dim=(1, 2)) + 0.1)
            spectral = spectral + (
                convergence.clamp_max(5).mean()
                + F.l1_loss((x + 0.01).log(), (z + 0.01).log())
            ) / len(self.windows)
        return torch.stack([mel, delta, spectral])
