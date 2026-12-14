"""Out-of-fold Mel prediction and vocoder-aware adaptation."""

import hashlib
import json
import random
import time

import numpy as np
import torch
from torch import nn

from .features import statistics
from .training import WideAcoustic, epoch, sample, scale


def training_rows(report):
    rows = json.loads(report.read_text(encoding="utf8"))["items"]
    assignments = {}
    for row in rows:
        if "error" in row:
            continue
        for key in ("source", "sample", "audio_sha256"):
            if assignments.setdefault((key, row[key]), row["split"]) != row["split"]:
                raise ValueError("Overlapping splits")
    return [r for r in rows if r["split"] == "train" and "error" not in r]


def make_folds(rows, seed):
    groups = {}
    for r in rows:
        groups.setdefault(r["source"], []).append(r)
    if len(groups) < 5:
        raise ValueError("Need five training sources")
    sources = sorted(groups)
    random.Random(seed).shuffle(sources)
    folds = [[] for _ in range(5)]
    for i, name in enumerate(sources):
        folds[i % 5].extend(groups[name])
    owner = {}
    for i, fold in enumerate(folds):
        for r in fold:
            if owner.setdefault(r["audio_sha256"], i) != i:
                raise ValueError("Remove duplicate training clips before cross-fitting")
    return folds


def crossfit(args):
    start = time.perf_counter()
    if args.epochs < 1:
        raise ValueError("Use positive epochs")
    folders = make_folds(training_rows(args.report), args.seed)
    root = args.report.parent
    args.output.mkdir(exist_ok=True, parents=True)
    log = dict(seed=args.seed, epochs=args.epochs, folds=[])
    for i, held in enumerate(folders):
        train = [r for j, f in enumerate(folders) if i != j for r in f]
        stats = statistics(root, train, "content")
        samples = [sample(root / r["sample"], stats, r["frames"], 0.6) for r in train]
        torch.manual_seed(args.seed + i)
        rng = random.Random(args.seed + i)
        model = WideAcoustic(stats).to(args.device)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, args.epochs, eta_min=2e-5
        )
        for _ in range(args.epochs):
            rng.shuffle(samples)
            epoch(model, samples, args.device, opt, 6)
            sched.step()
        model.eval()
        mean, std = scale(stats, "mel")
        with torch.no_grad():
            for r in held:
                x, _ = sample(root / r["sample"], stats, r["frames"], 0.6)
                pred = model(
                    x[None].to(args.device), torch.ones(1, len(x), device=args.device)
                )[0]
                np.savez(
                    args.output / r["sample"],
                    mel=(pred.cpu() * std + mean).numpy(),
                    digest=r["audio_sha256"],
                )
        log["folds"].append(
            dict(held=[r["sample"] for r in held], train=[r["sample"] for r in train])
        )
        log["seconds"] = time.perf_counter() - start
        (args.output / "folds.json").write_text(json.dumps(log, indent=2))
        print("Completed fold", i + 1, log["seconds"], flush=True)
        del opt, model, sched


class MelAdapter(nn.Module):
    """Local residual filter on time and Mel frequency, initialized to identity."""

    def __init__(self):
        super().__init__()
        self.stem = nn.Conv2d(5, 32, 3, padding=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(32, 32, 3, padding=d, dilation=d),
                nn.SiLU(),
                nn.Conv2d(32, 32, 3, padding=1),
            )
            for d in (1, 2, 4, 2, 1)
        )
        self.head = nn.Conv2d(32, 1, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, mel, prior, voiced):
        local = torch.nn.functional.avg_pool1d
        df = mel - local(mel, 5, 1, 2, count_include_pad=False)
        dt = mel - local(
            mel.transpose(1, 2), 5, 1, 2, count_include_pad=False
        ).transpose(1, 2)
        x = torch.stack(
            ((mel + 6) / 4, df, dt, prior, voiced.unsqueeze(-1).expand_as(mel)), 1
        )
        h = self.stem(x)
        for block in self.blocks:
            h = h + block(h) * 0.5
        return mel + 1.5 * self.head(h)[:, 0].tanh()


def spectral_loss(pred, ref):
    loss = 0
    for n in (512, 1024, 2048):
        both = torch.cat([pred, ref])
        mag = torch.stft(
            both,
            n,
            n // 4,
            window=torch.hann_window(n, device=pred.device),
            return_complex=True,
        ).abs()
        a, b = mag.chunk(2)
        log_diff = ((a + 0.01).log() - (b + 0.01).log()).abs().mean()
        sc = (a - b).flatten(1).norm(dim=1) / b.flatten(1).norm(dim=1).clamp_min(1.0)
        loss = loss + log_diff + sc.mean()
    return loss / 3


def examples(args):
    import torchaudio
    from .features import read_clip
    from .training import harmonic_prior
    from pathlib import Path
    import os

    root = Path(os.path.abspath(args.source)).resolve()
    rows = training_rows(args.report)
    folds = json.loads((args.oof / "folds.json").read_text())["folds"]
    ids = {r["sample"] for r in rows}
    held = [k for fold in folds for k in fold["held"]]
    if (
        len(folds) != 5
        or set(held) != ids
        or len(held) != len(ids)
        or any(set(f["train"]) != ids - set(f["held"]) for f in folds)
    ):
        raise ValueError("Need complete, disjoint crossfit predictions")
    samples = []
    for row in rows:
        audio, sr = read_clip(root, row)
        digest = hashlib.sha256(str(sr).encode() + audio.tobytes()).hexdigest()
        with (
            np.load(args.oof / row["sample"]) as oof,
            np.load(args.report.parent / row["sample"]) as data,
        ):
            if digest != row["audio_sha256"] or digest != oof["digest"].item():
                raise ValueError("Source changed, regenerate features and crossfit")
            mel = torch.from_numpy(data["mel"]).float()
            pred = torch.from_numpy(oof["mel"]).float()
            voiced = torch.from_numpy(data["voiced"]).float()
            prior = harmonic_prior(torch.from_numpy(data["f0"]).float(), voiced)
        wav = torchaudio.functional.resample(torch.from_numpy(audio), sr, 24000)
        samples.append((pred, prior, voiced, mel, wav))
    return samples


def adapt(args):
    from .reconstruct import load_vocos

    start = time.perf_counter()
    if args.steps < 1 or args.batch_size < 1:
        raise ValueError("Use positive steps and batch size")
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    samples = examples(args)
    device = args.device
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    if args.periodicity and not args.tune_vocos:
        raise ValueError("--periodicity requires --tune-vocos")
    if args.tune_vocos:
        return tune_vocos(args, samples, start)
    model = MelAdapter().to(device)
    vocoder = load_vocos(args.weights).requires_grad_(False).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.00025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=0.00002)
    args.output.mkdir(parents=True, exist_ok=True)
    log = dict(
        seed=args.seed,
        steps=args.steps,
        batch_size=args.batch_size,
        device=device,
        examples=len(samples),
        parameters=sum(p.numel() for p in model.parameters()),
        curve=[],
    )
    length = min(96, min(len(ex[0]) for ex in samples))
    if length < 20:
        raise ValueError("Use clips with at least 20 frames")
    margin = min(8, (length - 10) // 2)
    for step in range(1, args.steps + 1):
        parts = []
        for _ in range(args.batch_size):
            pred, prior, voiced, mel, wav = rng.choice(samples)
            j = rng.randint(0, len(pred) - length)
            clip = slice(j, j + length)
            # Anchor clean inputs so detail already present is not exaggerated.
            inp = mel if rng.random() < 0.15 else pred
            parts.append(
                (
                    inp[clip],
                    prior[clip],
                    voiced[clip],
                    mel[clip],
                    wav[j * 256 : (j + length - 1) * 256],
                )
            )
        inp, prior, voiced, mel, wav = [torch.stack(v).to(device) for v in zip(*parts)]
        fixed = model(inp, prior, voiced)
        # Vocos.decode is inference-only. Its two frozen modules retain the input gradient.
        audio = vocoder.head(vocoder.backbone(fixed.transpose(1, 2)))
        crop = slice(margin * 256, -margin * 256)
        spec = spectral_loss(audio[:, crop], wav[:, crop])
        l1 = (fixed - mel).abs().mean()
        loss = l1 + 0.8 * spec + 0.04 * (fixed - inp).square().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            log["curve"].append(dict(step=step, mel=l1.item(), spectral=spec.item()))
            log.update(
                seconds=time.perf_counter() - start,
                peak_cuda_bytes=torch.cuda.max_memory_allocated()
                if device == "cuda"
                else 0,
            )
            torch.save(model.state_dict(), args.output / "adapter.pt")
            (args.output / "adaptation.json").write_text(json.dumps(log, indent=2))
            print(step, log["curve"][-1], log["seconds"], flush=True)


def vocos_layers(vocoder):
    backbone = vocoder.backbone
    return nn.ModuleList([backbone.embed, *backbone.convnext[:2]])


def periodicity_loss(pred, ref):
    """Match short-time autocorrelation and its temporal changes without phase alignment."""
    frames = torch.cat([pred, ref]).unfold(1, 1024, 256)
    frames = frames * torch.hann_window(1024, device=pred.device)
    power = torch.fft.rfft(frames, n=2048).abs().square()
    corr = torch.fft.irfft(power, n=2048)
    a, b = (corr[:, :, 32:320] / corr[:, :, :1].clamp_min(0.01)).chunk(2)
    error = a - b
    return error.abs().mean() + 0.5 * error.diff(dim=1).abs().mean()


def tune_vocos(args, samples, start):
    from .reconstruct import load_vocos
    from copy import deepcopy

    device = args.device
    base = load_vocos(args.weights).requires_grad_(False).to(device)
    model = deepcopy(base)
    layers = vocos_layers(model).requires_grad_(True)
    opt = torch.optim.AdamW(layers.parameters(), lr=1e-5, weight_decay=0.0)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps, eta_min=1e-6)
    length = min(96, min(len(ex[0]) for ex in samples))
    if length < 20:
        raise ValueError("Use clips with at least 20 frames")
    margin = min(8, (length - 10) // 2) * 256
    rng = random.Random(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    log = dict(
        seed=args.seed,
        steps=args.steps,
        examples=len(samples),
        batch_size=args.batch_size,
        lr=1e-5,
        clean_probability=0.3,
        periodicity=args.periodicity,
        device=device,
        trainable=sum(p.numel() for p in layers.parameters()),
        total=sum(p.numel() for p in model.parameters()),
        curve=[],
    )
    for step in range(1, args.steps + 1):
        parts = []
        for _ in range(args.batch_size):
            pred, _, _, mel, wav = rng.choice(samples)
            j = rng.randint(0, len(pred) - length)
            clean = rng.random() < 0.3
            clip = slice(j, j + length)
            parts.append(
                (
                    (mel if clean else pred)[clip],
                    mel[clip],
                    wav[j * 256 : (j + length - 1) * 256],
                    clean,
                )
            )
        x, ref, audio = [torch.stack(v).to(device) for v in list(zip(*parts))[:3]]
        clean = torch.tensor([p[3] for p in parts], device=device)
        with torch.no_grad():
            teacher = base.backbone(ref.transpose(1, 2))
        hidden = model.backbone(x.transpose(1, 2))
        y = model.head(hidden)
        # Align clean features strongly; allow more correction on synthetic inputs.
        anchor = (hidden - teacher).abs().mean((1, 2))
        spec = spectral_loss(y[:, margin:-margin], audio[:, margin:-margin])
        if args.periodicity:
            period = periodicity_loss(y[:, margin:-margin], audio[:, margin:-margin])
            loss = spec + 2 * period + (anchor * torch.where(clean, 2.0, 0.12)).mean()
        else:
            loss = spec + (anchor * torch.where(clean, 1.0, 0.12)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            layers.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        schedule.step()
        if step == 1 or step % 100 == 0 or step == args.steps:
            log["curve"].append(
                dict(step=step, spectral=spec.item(), anchor=anchor.mean().item())
            )
            log.update(
                seconds=time.perf_counter() - start,
                peak_cuda_bytes=torch.cuda.max_memory_allocated()
                if device == "cuda"
                else 0,
            )
            if step == args.steps or step % 400 == 0:
                torch.save(
                    layers.state_dict(),
                    args.output
                    / ("vocos.pt" if step == args.steps else f"vocos-{step}.pt"),
                )
            (args.output / "vocos.json").write_text(json.dumps(log, indent=2))
            print(step, log["curve"][-1], log["seconds"], flush=True)
