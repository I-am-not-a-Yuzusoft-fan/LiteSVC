"""Single-speaker residual acoustic model with a target-only content dictionary."""

import hashlib
import json
import random
import time

import numpy as np
import torch
import torchaudio
from torch import nn
from torch.nn import functional as F

from . import pitch
from .features import read_clip, verify
from .nsf import Singer, Units, check_vocoder, conditioning, grid, mel_filters

RATES = (16000, 13400, 19000)


def training_rows(report):
    rows = []
    seen = {}
    for row in json.loads(report.read_text(encoding="utf8"))["items"]:
        split = row["split"]
        if split not in ("train", "val") or "error" in row:
            continue
        for key in ("source", "audio_sha256"):
            if seen.setdefault((key, row[key]), split) != split:
                raise ValueError("Training and validation overlap")
        rows.append(row)
    if {row["split"] for row in rows} != {"train", "val"}:
        raise ValueError("Need train and val")
    return rows


def prepare(report, source, models, output, device, rows=None):
    """Build a local training set, excluding test and review audio before decoding."""
    start = time.perf_counter()
    if rows is None:
        rows = training_rows(report)
    items = []
    root = source.absolute().resolve()
    filters = mel_filters()
    units = Units(models / "small.pt", device)
    for row in rows:
        split = row["split"]
        wav, sr = read_clip(root, row)
        digest = hashlib.sha256(str(sr).encode() + wav.tobytes()).hexdigest()
        if digest != row["audio_sha256"]:
            raise ValueError("Training source changed")
        seconds, frames, rms = grid(wav, sr)
        target = (
            (torch.fft.rfft(frames * torch.hann_window(2048)).abs() @ filters)
            .clamp_min(1e-5)
            .log()
        )
        with np.load(report.parent / row["sample"]) as data:
            if (
                data["audio_sha256"].item() != digest
                or json.loads(data["pitch_config"].item())["model_sha256"]
                != pitch.DIGEST
            ):
                raise ValueError("Regenerate pitch features")
            idx = (
                np.rint(seconds.numpy() * 24000 / 256)
                .astype(int)
                .clip(0, len(data["f0"]) - 1)
            )
            f0 = torch.from_numpy(data["f0"][idx]).float()
        audio = torchaudio.functional.resample(torch.from_numpy(wav), sr, 16000)
        rates = RATES if split == "train" else RATES[:1]
        codes = torch.stack([units(audio, seconds, rate).half() for rate in rates])
        items.append(
            dict(split=split, digest=digest, units=codes, mel=target, f0=f0, rms=rms)
        )
        if len(items) % 25 == 0:
            print(
                "Encoded", len(items), round(time.perf_counter() - start, 1), flush=True
            )
    output.mkdir(parents=True, exist_ok=True)
    (output / "features.json").write_text(
        json.dumps(
            dict(
                seconds=time.perf_counter() - start,
                training_views=list(RATES),
                device=device,
                train=sum(r["split"] == "train" for r in items),
                val=sum(r["split"] == "val" for r in items),
            ),
            indent=2,
        )
    )
    torch.save(items, output / "views.pt")
    print("Prepared", len(items), time.perf_counter() - start, flush=True)


def objective(model, units, controls, target, mask, clean=None):
    codes = model.encode(units)
    pred = model.decode(codes, controls, mask)
    err = (pred - target) * mask
    loss = err.abs().sum()
    dt = (err.diff(dim=1) * mask[:, 1:]).abs().sum()
    df = err.diff(dim=2).abs().sum()
    count = mask.sum() * 128
    total = (loss + 0.35 * dt + 0.18 * df) / count
    if clean is not None:
        # Keep the clean branch anchored by reconstruction. Resampled views
        # must carry the same phonetic content on the original time grid.
        with torch.no_grad():
            anchor = model.encode(clean)
        active = (controls[:, :, 2] > -6) * mask[:, :, 0]
        distance = 1 - (codes * anchor).sum(-1)
        total += 0.16 * (distance * active).sum() / active.sum().clamp_min(1)
    return total, loss / count


def batch(rows, rng, device, paired=False):
    n = 144
    items = []
    for row in rows:
        length = len(row["mel"])
        i = rng.randrange(max(1, length - n + 1))
        view = rng.choice([0, 0, 1, 2])
        segment = [
            row["units"][view],
            row["control"],
            row["mel"],
            torch.ones(length, 1),
        ]
        if paired:
            segment.append(row["units"][0])
        items.append(
            [F.pad(x[i : i + n], (0, 0, 0, max(0, n - length))) for x in segment]
        )
    return [torch.stack(t).to(device).float() for t in zip(*items)]


def fit(folder, steps, device, seed, consistent=False):
    start = time.perf_counter()
    torch.manual_seed(seed)
    rng = random.Random(seed)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = True
    rows = torch.load(folder / "views.pt", map_location="cpu", weights_only=True)
    train = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val"]
    model = Singer()
    for row in rows:
        row["control"] = conditioning(row["f0"], row["rms"])
    controls = torch.cat([r["control"] for r in train])
    colour = (
        torch.cat([r["mel"] for r in train]) - controls[:, 2:3] - 0.72 * controls[:, 3:]
    )
    for v in (0, 1):
        chosen = (controls[:, 1] == v) & (controls[:, 2] > -6)
        if not chosen.any():
            raise ValueError("Need voiced and unvoiced training audio")
        model.style[v] = colour[chosen].mean(0)
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00002)
    log = dict(
        consistent=consistent,
        steps=steps,
        seed=seed,
        train=len(train),
        val=len(val),
        device=device,
        parameters=sum(p.numel() for p in model.parameters()),
        curve=[],
    )
    best = float("inf")
    for step in range(1, steps + 1):
        model.train()
        args = batch(rng.choices(train, k=12), rng, device, paired=consistent)
        opt.zero_grad(set_to_none=True)
        loss, l1 = objective(model, *args)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 125 == 0 or step == steps:
            model.eval()
            with torch.no_grad():
                losses = []
                for row in val:
                    n = len(row["mel"])
                    fields = [
                        row["units"][0],
                        row["control"],
                        row["mel"],
                        torch.ones(n, 1),
                    ]
                    losses.append(
                        objective(model, *(x.float()[None].to(device) for x in fields))[
                            1
                        ]
                    )
                score = torch.stack(losses).mean().item()
                log["curve"].append(dict(step=step, train_l1=l1.item(), val_l1=score))
                if score < best:
                    best = score
                    log.update(best_step=step, best_val_l1=score)
                    torch.save(model.state_dict(), folder / "best.pt")
                log.update(
                    seconds=time.perf_counter() - start,
                    peak_cuda_bytes=torch.cuda.max_memory_allocated()
                    if device == "cuda"
                    else 0,
                )
                (folder / "training.json").write_text(json.dumps(log, indent=2))
                print(
                    "Step", step, round(score, 4), round(log["seconds"], 1), flush=True
                )
    model.load_state_dict(
        torch.load(folder / "best.pt", map_location=device, weights_only=True)
    )
    bank = []
    with torch.no_grad():
        for r in train:
            # Keep one code per ~23 ms, excluding silence.
            valid = r["rms"][::2] > 0.002
            codes = model.encode(r["units"][0, ::2].to(device).float()).cpu()
            bank.append(torch.cat([codes, r["control"][::2, 1:2]], 1)[valid])
    dictionary = torch.cat(bank).half()
    torch.save(dictionary, folder / "bank.pt")
    log["dictionary_frames"] = len(dictionary)
    (folder / "training.json").write_text(json.dumps(log, indent=2))


def package(folder, models, archive, reference, voice):
    import shutil

    check_vocoder(archive)
    bundle = folder / "bundle"
    bundle.mkdir()
    (bundle / "listen").mkdir()
    files = {
        "best.pt": folder / "best.pt",
        "bank.pt": folder / "bank.pt",
        "vocoder.oudep": archive,
        "listen/01-original.wav": reference,
    }
    for name in ("small.pt", "rmvpe.onnx"):
        files[name] = models / name
    hashes = {}
    for name, src in files.items():
        dest = bundle / name
        shutil.copyfile(src, dest)
        with dest.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (bundle / "voice.json").write_text(
        json.dumps(dict(model="nsf-v1", voice=voice, sha256=hashes), indent=2),
        encoding="utf8",
    )


def train(args):

    if args.steps < 1 or not args.voice.strip():
        raise ValueError("Need a voice name and positive steps")
    if args.output.exists():
        raise ValueError("Choose a new training directory")
    rows = training_rows(args.report)
    check_vocoder(args.vocoder)
    verify(args.models / "rmvpe.onnx", pitch.DIGEST)
    if not args.reference.is_file() or args.reference.suffix.lower() != ".wav":
        raise ValueError("Choose a WAV reference from the target speaker")
    torch.set_num_threads(3)
    prepare(args.report, args.source, args.models, args.output, args.device, rows)
    fit(args.output, args.steps, args.device, args.seed, args.consistent)
    package(args.output, args.models, args.vocoder, args.reference, args.voice)
