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
        h = self.project(torch.cat([content, x[:, :, 768:]], -1)).transpose(1, 2)
        for block in self.blocks:
            h = h + block(h * mask[:, None])
        return self.mel(h.transpose(1, 2))


def scale(stats, key):
    return torch.tensor(stats[key]["mean"], dtype=torch.float32), torch.tensor(
        stats[key]["std"], dtype=torch.float32
    ).clamp_min(1e-5)


def sample(path, stats, n):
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
    return torch.cat([content, controls], 1), normalize(mel, "mel")


def epoch(model, samples, device, opt=None):
    model.train(opt is not None)
    total = 0
    frames = 0
    with torch.set_grad_enabled(opt is not None):
        for i in range(0, len(samples), 4):
            xs, ys = zip(*samples[i : i + 4])
            lengths = torch.tensor([len(x) for x in xs])
            count = sum(map(len, xs))
            x = pad_sequence(xs, batch_first=True).to(device)
            target = pad_sequence(ys, batch_first=True).to(device)
            mask = (torch.arange(x.size(1))[None] < lengths[:, None]).to(device)
            error = (model(x, mask) - target).abs().mean(-1)
            loss = (error * mask).sum() / count
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss, check features and normalization")
            if opt is not None:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            total += loss.item() * count
            frames += count
    return total / frames, frames


def train(args):
    start = time.perf_counter()
    device = args.device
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
                sample(args.report.parent / row["sample"], stats, row["frames"])
            )
    if not all(sets.values()):
        raise ValueError("Need train and val samples")
    model = Acoustic().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0003)
    args.output.mkdir(parents=True, exist_ok=True)
    run = dict(
        seed=args.seed,
        device=device,
        torch=str(torch.__version__),
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        config=dict(
            content=768,
            bottleneck=128,
            hidden=256,
            dilations=[1, 2, 4, 8, 16, 32],
            mel=100,
            optimizer="AdamW",
            lr=0.0003,
            batch_size=4,
            epochs=args.epochs,
            loss="normalized valid-frame L1",
        ),
        curve=[],
    )
    best = float("inf")
    for step in range(1, args.epochs + 1):
        rng.shuffle(sets["train"])
        train_loss, n = epoch(model, sets["train"], device, opt)
        val_loss, v = epoch(model, sets["val"], device)
        run["curve"].append(
            dict(
                epoch=step,
                train_l1=train_loss,
                val_l1=val_loss,
                train_frames=n,
                val_frames=v,
            )
        )
        if val_loss < best:
            best = val_loss
            run.update(best_epoch=step, best_val_l1=best)
            torch.save(
                dict(model=model.state_dict(), stats=stats, epoch=step),
                args.output / "best.pt",
            )
        run.update(
            seconds=time.perf_counter() - start,
            peak_cuda_bytes=torch.cuda.max_memory_allocated()
            if device == "cuda"
            else 0,
        )
        (args.output / "training.json").write_text(
            json.dumps(run, indent=2), encoding="utf8"
        )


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
    state = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    model = Acoustic()
    model.load_state_dict(state["model"])
    model.eval().to(device)
    stats = state["stats"]
    mean, std = scale(stats, "mel")
    report = json.loads(args.report.read_text(encoding="utf8"))
    rows = [r for r in report["items"] if r["split"] == "val" and "error" not in r]
    if not rows:
        raise ValueError("No validation samples")
    args.output.mkdir(parents=True, exist_ok=True)
    pairs = []
    items = []
    for i, row in enumerate(rows):
        audio, sr = read_clip(Path(os.path.abspath(args.source)).resolve(), row)
        digest = hashlib.sha256(str(sr).encode() + audio.tobytes()).hexdigest()
        if row.get("audio_sha256", digest) != digest:
            raise ValueError("Comparison source changed, regenerate features")
        original = torchaudio.functional.resample(torch.from_numpy(audio), sr, 24000)
        n = row["frames"]
        x, target = sample(args.report.parent / row["sample"], stats, n)
        predicted = model(x[None].to(device), torch.ones(1, n, device=device))[0].cpu()
        pairs.append((original, target * std + mean, predicted * std + mean))
        items.append(dict(source=row["source"], start=row["start"], end=row["end"]))
    del model
    acoustic_seconds = time.perf_counter() - start
    vocoder = load_vocos(args.weights).to(device)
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
            name = f"{i + 1:02d}-{key}.wav"
            sf.write(args.output / name, signal.numpy(), 24000, subtype="FLOAT")
            items[i][key] = name
    result = dict(
        epoch=state["epoch"],
        device=device,
        items=items,
        acoustic_seconds=acoustic_seconds,
        seconds=time.perf_counter() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
    )
    (args.output / "comparison.json").write_text(
        json.dumps(result, indent=2), encoding="utf8"
    )
