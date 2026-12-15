"""Time-local refinement of cross-fitted Mel predictions."""

import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def extract(args):
    import os
    import torchaudio
    from .content import Content, DIGEST
    from .features import verify, read_clip
    import hashlib

    verify(args.whisper, DIGEST)
    encoder = Content(args.whisper)
    args.output.mkdir(exist_ok=True, parents=True)
    root = Path(os.path.abspath(args.source)).resolve()
    layers = []

    def collect(module, inputs, output):
        layers.append(output[0].cpu())

    for i in (2, 5, 8):
        encoder.encoder.blocks[i].register_forward_hook(collect)
    for row in json.loads(args.report.read_text(encoding="utf8"))["items"]:
        if row["split"] not in ("train", "val") or "error" in row:
            continue
        y, sr = read_clip(root, row)
        if (
            hashlib.sha256(str(sr).encode() + y.tobytes()).hexdigest()
            != row["audio_sha256"]
        ):
            raise ValueError("Source changed")
        audio = torchaudio.functional.resample(torch.from_numpy(y), sr, 16000)
        n = (len(audio) + 319) // 320
        layers.clear()
        for chunk in audio.split(480000):
            import whisper

            mel = whisper.log_mel_spectrogram(whisper.pad_or_trim(chunk))
            encoder.encoder(mel[None].to(encoder.device))
        features = torch.stack([torch.cat(layers[j::3])[:n] for j in range(3)], 1)
        torch.save(
            dict(
                digest=row["audio_sha256"], layers=F.layer_norm(features, (768,)).half()
            ),
            args.output / (row["sample"] + ".pt"),
        )


def conditions(wav, row, folder):
    import torchaudio

    if folder is None:
        raise ValueError("Transient refinement requires --intermediate")
    item = torch.load(
        folder / (row["sample"] + ".pt"), weights_only=True, map_location="cpu"
    )
    if item["digest"] != row["audio_sha256"]:
        raise ValueError("Stale intermediate features")
    layers = item["layers"].float()
    n = row["frames"]
    pos = (torch.arange(n) * 256 / 480).clamp_max(len(layers) - 1)
    hidden = layers[pos.long()].lerp(
        layers[pos.ceil().long()], pos.frac()[:, None, None]
    )
    # Centered short windows, two observations per Mel frame.
    spec = (
        torch.stft(
            wav,
            512,
            128,
            win_length=256,
            window=torch.hann_window(256),
            return_complex=True,
        )
        .abs()
        .T
    )
    bands = torchaudio.functional.melscale_fbanks(257, 0, 12000, 12, 24000)
    levels = (spec @ bands).clamp_min(1e-4).log()
    levels = levels[torch.arange(2 * n).clamp_max(len(levels) - 1)]
    local = F.avg_pool1d(levels.T[None], 31, 1, 15, count_include_pad=False)[0].T
    fast = torch.cat(
        [
            levels - local,
            levels.diff(dim=0, prepend=levels[:1]),
            levels - levels.quantile(0.95, dim=0),
        ],
        1,
    )
    return fast.reshape(n, -1), hidden.half()


class Transient(nn.Module):
    def __init__(self):
        super().__init__()
        self.mix = nn.Parameter(torch.zeros(3))
        self.content = nn.Sequential(nn.Linear(768, 64), nn.Dropout(0.15))
        self.fast = nn.Sequential(
            nn.Conv1d(36, 64, 5, padding=2), nn.SiLU(), nn.Conv1d(64, 64, 4, 2, 1)
        )
        self.input = nn.Linear(100 + 64 + 64 + 2, 192)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.GroupNorm(12, 192),
                nn.Conv1d(192, 192, 5, padding=2),
                nn.SiLU(),
                nn.Dropout(0.1),
                nn.Conv1d(192, 192, 1),
            )
            for _ in range(4)
        )
        self.low = nn.Sequential(
            nn.Conv1d(240, 128, 3, padding=1), nn.SiLU(), nn.Conv1d(128, 48, 1)
        )
        self.high = nn.Sequential(
            nn.Conv1d(192, 128, 3, padding=1), nn.SiLU(), nn.Conv1d(128, 52, 1)
        )

    def forward(self, mel, prior, v, p, fast, hidden):
        h = self.content((hidden.float() * self.mix.softmax(0)[:, None]).sum(2))
        short = self.fast(fast.reshape(len(mel), -1, 36).transpose(1, 2)).transpose(
            1, 2
        )
        z = self.input(
            torch.cat([(mel + 6) / 4, h, short, v[..., None], p[..., None]], -1)
        ).transpose(1, 2)
        for block in self.blocks:
            z = z + block(z)
        low = self.low(torch.cat([z, prior[:, :, :48].transpose(1, 2)], 1))
        return mel + torch.cat([low, self.high(z)], 1).transpose(1, 2)


def train(args, rng, start):
    from .adaptation import examples, training_rows
    from .refinement import periodicity, record

    samples = []
    for row, (pred, prior, v, truth, wav) in zip(
        training_rows(args.report), examples(args), strict=True
    ):
        samples.append(
            (
                pred,
                prior,
                v,
                periodicity(wav, len(v)),
                *conditions(wav, row, args.intermediate),
                truth,
            )
        )
    length = min(96, min(len(s[0]) for s in samples))
    args.output.mkdir(exist_ok=True, parents=True)
    model = Transient().to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.steps, eta_min=0.00002
    )
    log = dict(
        mode=args.mode,
        steps=args.steps,
        batch_size=args.batch_size,
        seed=args.seed,
        samples=len(samples),
        curve=[],
    )
    for step in range(1, args.steps + 1):
        batch = []
        for _ in range(args.batch_size):
            s = rng.choice(samples)
            i = rng.randint(0, len(s[0]) - length)
            batch.append([t[i : i + length] for t in s])
        *inputs, target = [torch.stack(ts).to(args.device) for ts in zip(*batch)]
        err = model(*inputs) - target
        loss = (
            err.abs().mean()
            + 0.65 * err.diff(dim=1).abs().mean()
            + 0.35 * err.diff(dim=2).abs().mean()
        )
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 250 == 0 or step == args.steps:
            torch.save(model.state_dict(), args.output / "transient.pt")
            record(args, log, step, loss, start)


def excitation(mel, wav, voiced, f0=None, trace=None):
    """Use source harmonic contrast for pitch-preserving resynthesis only."""
    import torchaudio

    spec = (
        torch.stft(wav, 1024, 256, window=torch.hann_window(1024), return_complex=True)
        .abs()
        .T[: len(mel)]
    )
    # Whiten in linear frequency before mapping the excitation to the Mel grid.
    envelope = F.avg_pool1d(spec[None], 19, 1, 9, count_include_pad=False)[0]
    residual = spec / envelope.clamp_min(1e-5)
    bands = torchaudio.functional.melscale_fbanks(513, 0, 12000, 100, 24000)
    contrast = (residual @ F.normalize(bands, p=1, dim=0)).clamp_min(0.005).log()

    def smooth(x):
        return F.avg_pool1d(x[None], 11, 1, 5, count_include_pad=False)[0]

    change = contrast - mel
    strength = F.avg_pool1d(voiced[None, None], 5, 1, 2)[0, 0] * voiced
    weight = ((72 - torch.arange(100)) / 20).clamp(0, 1)
    if f0 is not None:
        # Only pass detail near multiples of F0. Allow for the STFT main lobe.
        hz = torch.arange(spec.size(1)) * 24000 / 1024
        fundamental = f0[:, None].clamp_min(1)
        nearest = (hz / fundamental).round().clamp_min(1) * fundamental
        width = (30 + hz * 0.012).minimum(0.24 * fundamental)
        mask = torch.exp(-0.5 * ((hz - nearest) / width) ** 2)
        power = spec.square()
        share = (power * mask).sum(1) / power.sum(1).clamp_min(1e-9)
        # A missing fundamental can also indicate two voices sharing a subharmonic.
        base = (power * mask * (nearest == fundamental)).sum(1)
        support = (base / power.sum(1).clamp_min(1e-9) / 0.05).clamp(0, 1)
        share = share * (0.6 + 0.4 * support)
        strength = strength * F.avg_pool1d(share[None, None], 5, 1, 2)[0, 0]
        trace["harmonic_strength"] = (0.9 * strength).tolist()
        weight = weight * (mask @ F.normalize(bands, p=1, dim=0))
    result = mel + 0.9 * strength[:, None] * weight * (change - smooth(change)).clamp(
        -3, 3
    )
    return result + (
        mel.logsumexp(-1, keepdim=True) - result.logsumexp(-1, keepdim=True)
    )
