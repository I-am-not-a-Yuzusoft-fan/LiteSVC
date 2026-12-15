"""Single-speaker acoustic training on aligned, unpadded LiteSVC samples."""

import hashlib
import json
from pathlib import Path
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence


class Acoustic(nn.Module):
    def __init__(self):
        super().__init__()
        self.bottleneck = nn.Linear(768, 128)
        self.project = nn.Linear(131, 256)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(256, 256, 3, dilation=d, padding=d),
                nn.GELU(),
                nn.Conv1d(256, 256, 1),
            )
            for d in (1, 2, 4, 8, 16, 32)
        )
        self.mel = nn.Linear(256, 100)

    def forward(self, x, mask):
        content = self.bottleneck(x[:, :, :768])
        h = self.project(torch.cat([content, x[:, :, 768:771]], -1)).transpose(1, 2)
        for block in self.blocks:
            h = h + block(h * mask[:, None])
        output = self.mel(h.transpose(1, 2))
        return output + x[:, :, 771:] if x.size(-1) > 771 else output


WIDE_DILATIONS = (1, 2, 4, 8, 16, 1, 2, 4, 8, 16)


XL_DILATIONS = (1, 2, 4, 8, 16, 32) * 2


class WideAcoustic(nn.Module):
    """Predict spectral shape separately from frame level and harmonic contrast."""

    def __init__(self, stats, xl=False):
        width = 512 if xl else 384
        super().__init__()
        self.content = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width // 2))
        self.controls = nn.Sequential(
            nn.Linear(4, 128), nn.SiLU(), nn.Linear(128, width // 2)
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(width, width, 3, padding=d, dilation=d),
                nn.GELU(),
                nn.Dropout(0.14 if xl else 0.08),
                nn.Conv1d(width, width, 1),
            )
            for d in (XL_DILATIONS if xl else WIDE_DILATIONS)
        )
        self.norms = nn.ModuleList(nn.LayerNorm(width) for _ in self.blocks)
        self.head = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 200))
        self.harmonics = nn.Linear(100, width, bias=False) if xl else None
        mean, std = scale(stats, "rms")
        self.register_buffer("level_mean", mean)
        self.register_buffer("level_std", std)
        self.register_buffer("band_std", scale(stats, "mel")[1].clamp_min(0.1))

    def forward(self, x, mask):
        controls = x[:, :, 768:771]
        rms = controls[:, :, 2:3] * self.level_std + self.level_mean
        log_level = (rms.clamp_min(1e-5) / 0.02).log()
        h = torch.cat(
            [
                self.content(x[:, :, :768]),
                self.controls(torch.cat([controls, log_level / 3], -1)),
            ],
            -1,
        )
        if self.harmonics is not None and x.size(-1) > 771:
            h = h + self.harmonics(x[:, :, 771:])
        for norm, block in zip(self.norms, self.blocks):
            z = norm(h) * mask[:, :, None]
            h = h + block(z.transpose(1, 2)).transpose(1, 2) * 0.5
        shape, gain = self.head(h).chunk(2, -1)
        output = shape + log_level / self.band_std
        if x.size(-1) > 771:
            output = output + x[:, :, 771:] * (1 + 0.75 * gain.tanh())
        return output


def scale(stats, key):
    return torch.tensor(stats[key]["mean"], dtype=torch.float32), torch.tensor(
        stats[key]["std"], dtype=torch.float32
    ).clamp_min(1e-5)


def harmonic_prior(f0, voiced):
    """Log magnitude of a harmonic comb relative to a flat spectrum."""
    from torchaudio.functional import melscale_fbanks

    hz = torch.linspace(0, 12000, 513)
    pitch = f0[:, None].clamp_min(1)
    nearest = (hz / pitch).round().clamp_min(1) * pitch
    width = 24 + hz * 0.009
    comb = torch.exp(-0.5 * ((hz - nearest) / width).square())
    filters = melscale_fbanks(513, 0.0, 12000.0, 100, 24000)
    power = (comb @ filters) / filters.sum(0).clamp_min(1e-6)
    contrast = (power + 0.025).log()
    contrast = (
        contrast
        - torch.nn.functional.avg_pool1d(
            contrast[:, None], 9, stride=1, padding=4, count_include_pad=False
        )[:, 0]
    )
    return contrast * voiced[:, None]


def sample(path, stats, n, harmonic=0.0):
    with np.load(path) as data:
        if not {"content", "f0", "voiced", "rms", "mel"}.issubset(data.files):
            raise ValueError("Run features through the content stage first")
        content, f0, voiced, rms, mel = [
            torch.from_numpy(data[k][:n]).float()
            for k in ("content", "f0", "voiced", "rms", "mel")
        ]

    def normalize(x, key):
        mean, std = scale(stats, key)
        return (x - mean) / std

    pitch = normalize(f0.clamp_min(1).log(), "log_f0") * voiced
    controls = torch.stack([pitch, voiced, normalize(rms, "rms")], 1)
    if harmonic:
        prior = (
            harmonic
            * harmonic_prior(f0, voiced)
            / scale(stats, "mel")[1].clamp_min(0.1)
        )
        controls = torch.cat([controls, prior], 1)
    return torch.cat([content, controls], 1), normalize(mel, "mel")


def epoch(model, samples, device, opt=None, batch_size=4):
    model.train(opt is not None)
    total = 0
    frames = 0
    with torch.set_grad_enabled(opt is not None):
        for i in range(0, len(samples), batch_size):
            xs, ys = zip(*samples[i : i + batch_size])
            lengths = torch.tensor([len(x) for x in xs])
            count = sum(map(len, xs))
            x = pad_sequence(xs, batch_first=True).to(device)
            target = pad_sequence(ys, batch_first=True).to(device)
            mask = (torch.arange(x.size(1))[None] < lengths[:, None]).to(device)
            residual = model(x, mask) - target
            error = residual.abs().mean(-1)
            loss = (error * mask).sum() / count
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss, check features and normalization")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                objective = loss
                if isinstance(model, WideAcoustic):
                    dt = residual.diff(dim=1).abs().mean(-1)
                    df = residual.diff(dim=2).abs().mean(-1)
                    objective = (
                        loss
                        + 0.25 * ((dt * mask[:, 1:]).sum() + (df * mask).sum()) / count
                    )
                objective.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total += loss.item() * count
            frames += count
    return total / frames, frames


def train(args):
    start = time.perf_counter()
    device = args.device
    if not 0 <= args.harmonic <= 1:
        raise ValueError("Use --harmonic between 0 and 1")
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if args.xl:
        args.wide = True
    if args.epochs < 1:
        raise ValueError("Use at least one epoch")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    report = json.loads(args.report.read_text(encoding="utf8"))
    stats = report["stats"]
    sets = {"train": [], "val": []}
    assigned = {}
    for row in report["items"]:
        if row["split"] in sets and "error" not in row:
            for key in ("source", "sample", "audio_sha256"):
                if (
                    key in row
                    and assigned.setdefault((key, row[key]), row["split"])
                    != row["split"]
                ):
                    raise ValueError("Train and validation samples overlap")
            sets[row["split"]].append(
                sample(
                    args.report.parent / row["sample"],
                    stats,
                    row["frames"],
                    args.harmonic,
                )
            )
    if not all(sets.values()):
        raise ValueError("Need train and val samples")
    model = (WideAcoustic(stats, args.xl) if args.wide else Acoustic()).to(device)
    if args.wide and device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    schedule = (
        torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=2e-5)
        if args.wide
        else None
    )
    args.output.mkdir(parents=True, exist_ok=True)
    run = dict(
        seed=args.seed,
        device=device,
        torch=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        config=dict(
            harmonic=args.harmonic,
            wide=args.wide,
            xl=args.xl,
            content=768,
            bottleneck=256 if args.xl else 192 if args.wide else 128,
            hidden=512 if args.xl else 384 if args.wide else 256,
            dilations=XL_DILATIONS
            if args.xl
            else WIDE_DILATIONS
            if args.wide
            else [1, 2, 4, 8, 16, 32],
            delta_weight=0.25 if args.wide else 0,
            schedule="cosine" if args.wide else "constant",
            mel=100,
            optimizer="AdamW",
            lr=0.0003,
            batch_size=args.batch_size,
            epochs=args.epochs,
            loss="normalized valid-frame L1",
        ),
        curve=[],
    )
    best = float("inf")
    for step in range(1, args.epochs + 1):
        rng.shuffle(sets["train"])
        train_loss, n = epoch(model, sets["train"], device, opt, args.batch_size)
        val_loss, v = epoch(model, sets["val"], device, batch_size=args.batch_size)
        run["curve"].append(
            dict(
                epoch=step,
                lr=opt.param_groups[0]["lr"],
                train_l1=train_loss,
                val_l1=val_loss,
                train_frames=n,
                val_frames=v,
            )
        )
        if schedule is not None:
            schedule.step()
        if val_loss < best:
            best = val_loss
            run.update(best_epoch=step, best_val_l1=best)
            torch.save(
                dict(
                    model=model.state_dict(),
                    stats=stats,
                    epoch=step,
                    harmonic=args.harmonic,
                    wide=args.wide,
                    xl=args.xl,
                ),
                args.output / "best.pt",
            )
        run.update(
            seconds=time.perf_counter() - start,
            peak_reserved_bytes=torch.cuda.max_memory_reserved()
            if device == "cuda"
            else 0,
            peak_cuda_bytes=torch.cuda.max_memory_allocated()
            if device == "cuda"
            else 0,
        )
        (args.output / "training.json").write_text(
            json.dumps(run, indent=2), encoding="utf8"
        )


def enhance(mel, prior):
    """Restore local contrast, preserving each frame's total Mel magnitude."""
    from torch.nn.functional import avg_pool1d

    y = mel + 0.18 * prior

    def smooth(x):
        return avg_pool1d(x[None], 5, 1, 2, count_include_pad=False)[0]

    dt = (y - smooth(y.T).T).clamp(-1.5, 1.5)
    df = (y - smooth(y)).clamp(-1.5, 1.5)
    sharp = y + 0.28 * dt + 0.18 * df
    return sharp + (mel.logsumexp(-1, keepdim=True) - sharp.logsumexp(-1, keepdim=True))


def load_acoustic(path, device):
    state = torch.load(path, weights_only=True, map_location="cpu")
    model = (
        WideAcoustic(state["stats"], state.get("xl", False))
        if state.get("wide")
        else Acoustic()
    )
    model.load_state_dict(state["model"])
    model.eval().to(device)
    return model, state


@torch.inference_mode()
def compare(args):
    import soundfile as sf
    import torchaudio
    from .features import read_clip
    from .reconstruct import load_vocos

    device = args.device
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    else:
        torch.set_num_threads(2)
    start = time.perf_counter()
    model, state = load_acoustic(args.checkpoint, device)
    second = None
    if args.ensemble:
        second, other = load_acoustic(args.ensemble, device)
        if other["stats"] != state["stats"] or other.get("harmonic", 0) != state.get(
            "harmonic", 0
        ):
            raise ValueError(
                "Ensemble needs matching normalization statistics and harmonic strength"
            )
    stats = state["stats"]
    mean, std = scale(stats, "mel")
    report = json.loads(args.report.read_text(encoding="utf8"))
    rows = [r for r in report["items"] if r["split"] == "val" and "error" not in r]
    if not rows:
        raise ValueError("No validation samples")
    args.output.mkdir(parents=True, exist_ok=True)
    flow = None
    mode = None
    if args.refiner:
        from .refinement import Flow, periodicity

        if args.adapter or args.vocos_tuning:
            raise ValueError("--refiner loads its own adapter and vocoder changes")
        mode = json.loads((args.refiner / "training.json").read_text())["mode"]
        if mode == "flow":
            if not 0 <= args.flow_noise <= 1:
                raise ValueError("Use --flow-noise from 0 to 1")
            flow = Flow().to(device)
            flow.load_state_dict(
                torch.load(
                    args.refiner / "flow.pt", map_location="cpu", weights_only=True
                )
            )
            flow.eval()
        elif mode == "transient":
            from .transients import Transient, conditions

            transient = Transient()
            transient.load_state_dict(
                torch.load(
                    args.refiner / "transient.pt", weights_only=True, map_location="cpu"
                )
            )
            transient.eval().to(device)
        elif mode in ("gan", "joint"):
            args.adapter = args.refiner / "adapter.pt"
            if mode == "joint":
                args.vocos_tuning = args.refiner / "vocos.pt"
        else:
            raise ValueError("Unknown refiner")
    if args.continuous:
        if not args.adapter or args.refiner:
            raise ValueError("--continuous needs --adapter without --refiner")
        from .refinement import periodicity

        mode = "continuous"
    adapter = None
    if args.adapter:
        from .adaptation import MelAdapter

        adapter = MelAdapter()
        adapter.load_state_dict(
            torch.load(args.adapter, weights_only=True, map_location="cpu")
        )
        adapter.eval().to(device)
    pairs = []
    items = []
    for i, row in enumerate(rows):
        audio, sr = read_clip(Path(os.path.abspath(args.source)).resolve(), row)
        digest = hashlib.sha256(str(sr).encode() + audio.tobytes()).hexdigest()
        if row.get("audio_sha256", digest) != digest:
            raise ValueError("Comparison source changed, regenerate features")
        original = torchaudio.functional.resample(torch.from_numpy(audio), sr, 24000)
        n = row["frames"]
        x, target = sample(
            args.report.parent / row["sample"], stats, n, state.get("harmonic", False)
        )
        inputs = x[None].to(device)
        mask = torch.ones(1, n, device=device)
        predicted = model(inputs, mask)[0]
        if second is not None:
            predicted = (predicted + second(inputs, mask)[0]) * 0.5
        mel = predicted.cpu() * std + mean
        if adapter is not None or flow is not None or mode == "transient":
            with np.load(args.report.parent / row["sample"]) as data:
                prior = harmonic_prior(torch.from_numpy(data["f0"]).float(), x[:, 769])
            voiced = x[:, 769]
            if mode:
                confidence = periodicity(original, n)
            if mode == "transient":
                features = (
                    mel,
                    prior,
                    voiced,
                    confidence,
                    *conditions(original, row, args.intermediate),
                )
                mel = transient(*(t[None].to(device) for t in features))[0].cpu()
            elif flow is not None:
                mel = flow.solve(
                    mel[None].to(device),
                    prior[None].to(device),
                    voiced[None].to(device),
                    confidence[None].to(device),
                    int(digest[:8], 16),
                    args.flow_noise,
                )[0].cpu()
            else:
                if mode:
                    voiced = voiced * (0.4 + 0.6 * confidence)
                    prior = prior * voiced[:, None]
                mel = adapter(
                    mel[None].to(device),
                    prior[None].to(device),
                    voiced[None].to(device),
                )[0].cpu()
        if args.detail:
            prior = x[:, 771:] * std if x.size(-1) > 771 else torch.zeros_like(mel)
            enhanced = enhance(mel, prior)
            if state.get("xl"):
                # Ramp in only after a sustained voiced onset; taper before release.
                voiced = x[:, 769]
                occupancy = torch.nn.functional.avg_pool1d(
                    voiced[None, None], 11, 1, 5
                )[0, 0]
                weight = voiced * ((occupancy - 0.55) / 0.45).clamp(0, 1)
                mel = torch.lerp(mel, enhanced, weight[:, None])
            else:
                mel = enhanced
        if args.excitation:
            from .transients import excitation

            trace = {}
            f0 = None
            if getattr(args, "selective_harmonics", False):
                with np.load(args.report.parent / row["sample"]) as data:
                    f0 = torch.from_numpy(data["f0"]).float()
            mel = excitation(mel, original, x[:, 769], f0, trace)
        pairs.append((original, target * std + mean, mel))
        items.append(dict(source=row["source"], start=row["start"], end=row["end"]))
        if args.excitation:
            items[-1].update(trace)
    del model, second
    acoustic_seconds = time.perf_counter() - start
    vocoder = load_vocos(args.weights).to(device)
    if args.vocos_tuning:
        from .adaptation import vocos_layers

        vocos_layers(vocoder).load_state_dict(
            torch.load(args.vocos_tuning, weights_only=True, map_location="cpu")
        )
    for i, (original, real, pred) in enumerate(pairs):
        for key, signal in (
            ("original", original),
            ("real", real),
            ("predicted", pred),
        ):
            if key != "original":
                signal = vocoder.decode(signal.T[None].to(device))[0].cpu()
            if (
                not torch.isfinite(signal).all()
                or signal.std() < 1e-5
                or abs(len(signal) - len(original)) > 256
            ):
                raise ValueError(
                    f"Invalid {key} reconstruction for {items[i]['source']}"
                )
            if key == "predicted" and (
                args.detail
                or args.excitation
                or args.adapter
                or args.vocos_tuning
                or mode
            ):
                signal = signal / (signal.abs().max() / 0.97).clamp_min(1.0)
            name = f"{i + 1:02d}-{key}.wav"
            sf.write(args.output / name, signal.numpy(), 24000, subtype="FLOAT")
            items[i][key] = name
    result = dict(
        epoch=state["epoch"],
        refiner=mode,
        flow_noise=args.flow_noise if flow is not None else None,
        model_count=2 if args.ensemble else 1,
        second_epoch=other["epoch"] if args.ensemble else None,
        detail=args.detail,
        excitation=args.excitation,
        adapter=args.adapter.name if args.adapter else None,
        vocos_tuning=args.vocos_tuning.name if args.vocos_tuning else None,
        device=device,
        items=items,
        acoustic_seconds=acoustic_seconds,
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
    )
    (args.output / "comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
