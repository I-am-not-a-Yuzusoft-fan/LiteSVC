"""Train residual Mel refiners exclusively on cross-fitted training predictions."""

import json
import random
import time
import torch
from torch import nn
from torch.nn import functional as F
from .adaptation import examples


def periodicity(audio, n):
    # One scalar per frame from the source waveform only, with no target spectrum.
    frames = F.pad(audio, (512, 512)).unfold(0, 1024, 256)[:n]
    frames = frames - frames.mean(-1, keepdim=True)
    autocorr = torch.fft.irfft(torch.fft.rfft(frames, n=2048).abs().square())
    value = autocorr[:, 32:320].amax(-1) / autocorr[:, 0].clamp_min(0.001)
    return value.clamp(0, 1)


class Flow(nn.Module):
    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(8, 32, 3, padding=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=d, dilation=d),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1),
            )
            for d in (1, 2, 4, 2, 1)
        )
        self.head = nn.Conv2d(32, 1, 3, padding=1)

    def forward(self, z, t, mel, prior, v, p):
        df = mel - F.avg_pool1d(mel, 5, 1, 2, count_include_pad=False)
        dt = mel - F.avg_pool1d(
            mel.transpose(1, 2), 5, 1, 2, count_include_pad=False
        ).transpose(1, 2)
        x = torch.stack(
            [
                z,
                t.expand_as(z),
                (mel + 6) / 4,
                df,
                dt,
                prior,
                v[..., None].expand_as(z),
                p[..., None].expand_as(z),
            ],
            1,
        )
        h = self.stem(x)
        for block in self.blocks:
            h = h + 0.5 * block(h)
        return self.head(h)[:, 0]

    def solve(self, mel, prior, v, p, seed, noise, steps=12):
        generator = torch.Generator(device=mel.device).manual_seed(seed)
        z = torch.randn(mel.shape, device=mel.device, generator=generator) * noise
        for i in range(steps):
            t = z.new_full((len(z), 1, 1), i / steps)
            z = z + self(z, t, mel, prior, v, p) / steps
        return mel + z.clamp(-2, 2)


def batches(samples, rng, count, batch_size, device):
    length = min(80, min(len(s[0]) for s in samples))
    if length < 24:
        raise ValueError("Need at least 24 frames per sample")
    for step in range(1, count + 1):
        batch = []
        for _ in range(batch_size):
            pred, prior, v, mel, wav, p = rng.choice(samples)
            start = rng.randint(0, len(pred) - length)
            sl = slice(start, start + length)
            batch.append(
                (
                    pred[sl],
                    prior[sl],
                    v[sl],
                    mel[sl],
                    wav[start * 256 : (start + length - 1) * 256],
                    p[sl],
                )
            )
        yield step, [torch.stack(group).to(device) for group in zip(*batch)]


def refine(args):
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("Use positive batch size and steps")
    start = time.perf_counter()
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = args.device
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if args.mode == "transient":
        from .transients import train

        return train(args, rng, start)
    samples = [(*s, periodicity(s[-1], len(s[0]))) for s in examples(args)]
    args.output.mkdir(parents=True, exist_ok=True)
    if args.mode != "flow":
        return train_joint(args, samples, rng, start)
    model = Flow().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=2e-5)
    log = dict(
        mode=args.mode,
        steps=args.steps,
        seed=args.seed,
        batch_size=args.batch_size,
        samples=len(samples),
        curve=[],
    )
    for step, (mel, prior, v, target, _, p) in batches(
        samples, rng, args.steps, args.batch_size, device
    ):
        t = torch.rand(len(mel), 1, 1, device=device)
        noise = 0.55 * torch.randn_like(mel)
        goal = target - mel
        z = noise.lerp(goal, t)
        velocity = model(z, t, mel, prior, v, p)
        loss = F.mse_loss(velocity, goal - noise)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 250 == 0 or step == args.steps:
            torch.save(model.state_dict(), args.output / "flow.pt")
            record(args, log, step, loss, start)


def record(args, log, step, loss, start):
    log["curve"].append(dict(step=step, loss=loss.item()))
    log.update(
        seconds=time.perf_counter() - start,
        peak_bytes=torch.cuda.max_memory_allocated() if args.device == "cuda" else 0,
    )
    (args.output / "training.json").write_text(json.dumps(log, indent=2))
    print(args.mode, step, loss.item(), log["seconds"], flush=True)


def phase_loss(y, ref):
    """Magnitude-weighted adjacent-frame phase increments, invariant to global phase."""
    stft = torch.stft(
        torch.cat((y, ref)),
        1024,
        256,
        window=torch.hann_window(1024, device=y.device),
        return_complex=True,
    )
    changes = stft[:, :, 1:] * stft[:, :, :-1].conj()
    a, b = changes.chunk(2)
    weights = b.abs().sqrt()
    cos = (a * b.conj()).real / (a.abs() * b.abs()).clamp_min(1e-5)
    return ((1 - cos) * weights).sum() / weights.sum().clamp_min(1.0)


class PatchCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 5, 2, 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(32, 64, 5, 2, 2),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 96, 3, 2, 1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(96, 1, 3, padding=1),
        )

    def forward(self, x):
        return self.net((x[:, None] + 6) / 4)


def train_joint(args, samples, rng, start):
    from .adaptation import MelAdapter, periodicity_loss, spectral_loss, vocos_layers
    from .reconstruct import load_vocos

    if not args.weights or not args.adapter:
        raise ValueError("Specify --weights and --adapter for joint or gan training")
    device = args.device
    adapter = MelAdapter().to(device)
    adapter.load_state_dict(
        torch.load(args.adapter, map_location="cpu", weights_only=True)
    )
    vocoder = load_vocos(args.weights).requires_grad_(False).to(device)
    layers = vocos_layers(vocoder)
    adversarial = args.mode == "gan"
    groups = [dict(params=adapter.parameters(), lr=0.00012)]
    if adversarial:
        critic = PatchCritic().to(device)
        dopt = torch.optim.AdamW(critic.parameters(), lr=0.00015, betas=(0.5, 0.9))
    else:
        layers.requires_grad_(True)
        groups.append(dict(params=layers.parameters(), lr=0.000006))
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)
    log = dict(
        mode=args.mode,
        steps=args.steps,
        seed=args.seed,
        batch_size=args.batch_size,
        samples=len(samples),
        curve=[],
    )
    for step, (mel, prior, v, target, wav, p) in batches(
        samples, rng, args.steps, args.batch_size, device
    ):
        # Reduce harmonic emphasis during breaths and weakly periodic speech.
        gate = v * (0.4 + 0.6 * p)
        inp = torch.where(torch.rand(len(v), 1, 1, device=device) < 0.15, target, mel)
        fixed = adapter(inp, prior * gate[..., None], gate)
        y = vocoder.head(vocoder.backbone(fixed.transpose(1, 2)))
        edge = min(8, (mel.size(1) - 12) // 2) * 256
        y, wav = y[:, edge:-edge], wav[:, edge:-edge]
        loss = (
            F.l1_loss(fixed, target)
            + 0.8 * spectral_loss(y, wav)
            + 0.6 * periodicity_loss(y, wav)
        )
        if adversarial:
            critic.requires_grad_(True)
            dopt.zero_grad(set_to_none=True)
            dloss = 0.5 * (
                (critic(target) - 1).square().mean()
                + critic(fixed.detach()).square().mean()
            )
            dloss.backward()
            dopt.step()
            critic.requires_grad_(False)
            loss = loss + 0.15 * (critic(fixed) - 1).square().mean()
        else:
            loss = loss + 0.15 * phase_loss(y, wav)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        for group in opt.param_groups:
            torch.nn.utils.clip_grad_norm_(
                group["params"], 1.0, error_if_nonfinite=True
            )
        opt.step()
        schedule.step()
        if step % 250 == 0 or step == args.steps:
            torch.save(adapter.state_dict(), args.output / "adapter.pt")
            if not adversarial:
                torch.save(layers.state_dict(), args.output / "vocos.pt")
            record(args, log, step, loss, start)
