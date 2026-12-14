"""Synthetic GPU smoke test only. No audio, encoder, or vocoder."""

import torch
from torch import nn


class AcousticModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.project = nn.Conv1d(768 + 3, 256, 1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(256, 256, 3, dilation=d, padding=d),
                nn.GELU(),
                nn.Conv1d(256, 256, 1),
            )
            for d in (1, 2, 4, 8, 16, 32)
        )
        self.mel = nn.Conv1d(256, 80, 1)

    def forward(self, content, log_f0, voiced, energy):
        # All features must be aligned to the same frame grid.
        x = self.project(torch.cat([content, log_f0, voiced, energy], dim=1))
        for block in self.blocks:
            x = x + block(x)
        return self.mel(x)


if __name__ == "__main__":
    torch.manual_seed(42)
    model = AcousticModel().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    torch.cuda.reset_peak_memory_stats()
    for _ in range(5):
        x = torch.randn(4, 771, 300, device="cuda")
        target = torch.randn(4, 80, 300, device="cuda")
        opt.zero_grad(set_to_none=True)
        pred = model(*x.split([768, 1, 1, 1], dim=1))
        loss = nn.functional.l1_loss(pred, target)
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    torch.cuda.synchronize()
    print("params", sum(p.numel() for p in model.parameters()))
    print("peak allocated MiB", torch.cuda.max_memory_allocated() / 2**20)
    print("peak reserved MiB", torch.cuda.max_memory_reserved() / 2**20)
