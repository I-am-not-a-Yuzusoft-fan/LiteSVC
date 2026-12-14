from zipfile import BadZipFile
import time
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def read_clip(root, row):
    path = (root / row["source"]).resolve()
    if not path.is_relative_to(root):
        raise ValueError("audio path outside source")
    start, end = row["start"], row["end"]
    with sf.SoundFile(path) as f:
        if not 0 <= start < end <= len(f):
            raise ValueError("invalid audio interval")
        f.seek(start)
        y = f.read(end - start, dtype="float32", always_2d=True).mean(1)
        if not np.isfinite(y).all() or len(y) < f.samplerate * 0.05:
            raise ValueError("invalid or too short audio")
        return y, f.samplerate


def mel_features(y, sr):
    import torch
    import torchaudio as ta

    x = ta.functional.resample(torch.from_numpy(y), sr, 24000)
    grid = np.arange(0, len(x), 256)
    mel = ta.transforms.MelSpectrogram(
        sample_rate=24000, n_fft=1024, hop_length=256, n_mels=100, power=1
    )(x)
    rms = (
        torch.nn.functional.pad(x[None], (512, 512), mode="reflect")
        .unfold(1, 1024, 256)
        .square()
        .mean(-1)
        .sqrt()[0]
    )
    return dict(
        time=grid / 24000,
        mel=mel.T[: len(grid)].clamp_min(1e-7).log().numpy(),
        rms=rms[: len(grid)].numpy(),
    )


def statistics(output, rows, until):
    sums = {}
    squares = {}
    counts = {}
    for row in rows:
        if row["split"] != "train" or "error" in row:
            continue
        with np.load(output / row["sample"]) as data:
            keys = ["mel", "rms"]
            if until != "mel":
                keys.append("log_f0")
            for key in keys:
                if key == "log_f0":
                    x = np.log(data["f0"][data["voiced"]].astype(np.float64))
                    if not len(x):
                        continue
                else:
                    x = data[key].astype(np.float64)
                sums[key] = sums.get(key, 0) + x.sum(0)
                squares[key] = squares.get(key, 0) + (x * x).sum(0)
                counts[key] = counts.get(key, 0) + len(x)
    stats = dict(frames=counts.get("mel", 0))
    for key, n in counts.items():
        mean = sums[key] / n
        std = np.sqrt(np.maximum(0, squares[key] / n - mean * mean))
        stats[key] = dict(count=n, mean=mean.tolist(), std=std.tolist())
    return stats


def verify(path, digest):
    if not path.is_file():
        raise ValueError(f"Missing {path}, set --models to the model directory")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Invalid SHA-256 for {path}, check the model download")


def model_stage(args, rows, root, stage):
    if stage == "pitch":
        from .pitch import Pitch as Model, DIGEST

        weights = args.models / "rmvpe.onnx"
    else:
        from .content import Content as Model, DIGEST

        weights = args.models / "small.pt"
    config = dict(model_sha256=DIGEST, version=1, sr=16000)
    options = {}
    if stage == "pitch":
        options["threshold"] = args.threshold
        config.update(options)
    key = stage + "_config"
    model = None
    for row in rows:
        if "error" in row:
            continue
        path = args.output / row["sample"]
        with np.load(path) as sample:
            if key in sample and json.loads(sample[key].item()) == config:
                row["cache"][stage] = "hit"
                continue
            reason = "config changed" if key in sample else row["cache"]["mel"]
            row["cache"][stage] = "missing" if reason == "hit" else reason
            data = dict(sample)
            data[key] = json.dumps(config)
        if model is None:
            import torch
            import torchaudio as ta

            verify(weights, DIGEST)
            if stage == "content" and torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            model = Model(weights)
        y, sr = read_clip(root, row)
        audio = ta.functional.resample(torch.from_numpy(y), sr, 16000)
        with torch.inference_mode():
            data.update(model(audio, data["time"], **options))
        np.savez(path, **data)
    if model is None:
        return "cache", 0
    if stage == "content" and model.device == "cuda":
        return "cuda", torch.cuda.max_memory_allocated()
    return "cpu", 0


def features(args):
    if not 0 <= args.threshold <= 1:
        raise ValueError("--threshold must be between 0 and 1")
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(
        json.loads(args.manifest.with_name("source.json").read_text(encoding="utf8"))
    ).resolve()
    rows = []
    for item in json.loads(args.manifest.read_text(encoding="utf8"))["items"]:
        if item["split"] == "review":
            continue
        row = dict(item)
        rows.append(row)
        try:
            y, sr = read_clip(root, row)
        except (ValueError, RuntimeError, OSError) as exc:
            row["error"] = f"audio: {exc}"
            continue
        row["seconds"] = len(y) / sr
        if not np.any(y):
            row["error"] = "silent audio"
            continue
        identity = json.dumps([row["source"], row["start"], row["end"]])
        row["sample"] = hashlib.sha256(identity.encode()).hexdigest() + ".npz"
        row["audio_sha256"] = hashlib.sha256(str(sr).encode() + y.tobytes()).hexdigest()
        row["cache"] = {}
    stages = {}
    started = time.perf_counter()
    device = "cache"
    for row in rows:
        if "error" in row:
            continue
        path = args.output / row["sample"]
        config = {"sr": 24000, "hop": 256, "n_fft": 1024, "n_mels": 100, "version": 1}
        reason = "missing"
        if path.exists():
            try:
                with np.load(path) as data:
                    if data["audio_sha256"].item() != row["audio_sha256"]:
                        reason = "audio changed"
                    elif json.loads(data["mel_config"].item()) != config:
                        reason = "config changed"
                    else:
                        for name in data.files:
                            data[name]  # verify ZIP integrity before reuse
                        reason = "hit"
                        row["frames"] = len(data["time"])
            except (BadZipFile, ValueError, KeyError, OSError, EOFError):
                reason = "invalid cache"
        row["cache"]["mel"] = reason
        if reason != "hit":
            y, sr = read_clip(root, row)
            device = "cpu"
            data = mel_features(y, sr)
            row["frames"] = len(data["time"])
            np.savez(
                path,
                **data,
                audio_sha256=row["audio_sha256"],
                mel_config=json.dumps(config),
            )
    stages["mel"] = dict(
        seconds=time.perf_counter() - started, device=device, peak_cuda_bytes=0
    )
    if args.until != "mel" and any("sample" in row for row in rows):
        for stage in ("pitch", "content"):
            started = time.perf_counter()
            device, peak = model_stage(args, rows, root, stage)
            stages[stage] = dict(
                seconds=time.perf_counter() - started,
                device=device,
                peak_cuda_bytes=peak,
            )
            if stage == args.until:
                break
    report = dict(
        stages=stages, items=rows, stats=statistics(args.output, rows, args.until)
    )
    (args.output / "report.json").write_text(
        json.dumps(report, indent=2), encoding="utf8"
    )
