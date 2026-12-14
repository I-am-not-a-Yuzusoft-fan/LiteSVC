import shutil
import hashlib
import json

import numpy as np
import soundfile as sf


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf8")


def measure(x, sr):
    y = x.mean(axis=1)
    step = max(1, sr // 50)
    frames = np.pad(y, (0, -len(y) % step)).reshape(-1, step)
    energy = np.sqrt(np.mean(frames**2, axis=1))
    active = energy > max(0.00178, np.percentile(energy, 95) * 0.0562)
    # Estimate periodicity on 40 ms windows using normalized autocorrelation.
    z = y[:: max(1, sr // 8000)]
    rate = sr / max(1, sr // 8000)
    n = int(rate * 0.04)
    hz = []
    if len(z) >= n and n >= 80:
        a = np.lib.stride_tricks.sliding_window_view(z, n)[:: n // 2]
        a = a - a.mean(1, keepdims=True)
        r = np.fft.irfft(abs(np.fft.rfft(a, 2 * n)) ** 2)
        lag = np.arange(int(rate / 700), int(rate / 80) + 1)
        b = np.cumsum(np.pad(a * a, ((0, 0), (1, 0))), axis=1)
        c = 2 * r[:, lag] / (b[:, n - lag] + b[:, [-1]] - b[:, lag] + 1e-9)
        v = c[:, 1:-1] * ((c[:, 1:-1] > c[:, :-2]) & (c[:, 1:-1] >= c[:, 2:]))
        ok = (v.max(1) > 0.7) & (b[:, -1] / n > 1e-5)
        hz = (
            rate
            / lag[1:-1][
                (v >= np.maximum(0.7, v.max(1, keepdims=True) * 0.93)).argmax(1)
            ][ok]
        )
    seconds = len(y) / sr
    flags = [
        k
        for k, v in dict(
            short=np.any(x) and (seconds < 1 or active.sum() < 25),
            long=seconds > 10,
            silent=not np.any(x),
            weak_pitch=len(hz) < 10,
            peak=(abs(x) >= 0.999).sum() > 50,
        ).items()
        if v
    ]
    return dict(
        sr=sr,
        channels=x.shape[1],
        seconds=seconds,
        rms=float(np.sqrt(np.mean(y * y))),
        active=min(seconds, int(active.sum()) / 50),
        hz=float(np.median(hz)) if len(hz) else 0,
        sha256=hashlib.sha256(x.tobytes()).hexdigest(),
        flags=flags,
    )


def audit(args):
    source = args.source.resolve()
    if not source.is_dir() or args.output.resolve().is_relative_to(source):
        raise ValueError("Choose a source directory and a separate output directory")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {}
    seen = set()
    for path in sorted(source.rglob("*")):
        if path.suffix.lower() not in {".wav", ".ogg", ".flac"} or not path.is_file():
            continue
        name = path.relative_to(source).as_posix()
        try:
            x, sr = sf.read(path, dtype="float32", always_2d=True)
            if not len(x) or not np.isfinite(x).all():
                raise ValueError("Invalid samples")
        except (RuntimeError, ValueError) as exc:
            report[name] = dict(flags=["decode"], error=str(exc))
            continue
        row = report[name] = measure(x, sr)
        if row["sha256"] in seen:
            row["flags"].append("duplicate")
        seen.add(row["sha256"])
    save(args.output / "audit.json", report)
    save(args.output / "source.json", str(source))


def boundaries(x, sr):
    step = sr // 50
    y = x.mean(1)
    frames = y[: len(y) // step * step].reshape(-1, step)
    silent = np.mean(frames**2, axis=1) < 1e-5
    edges = np.flatnonzero(np.diff(np.r_[False, silent, False]))
    cuts = [0]
    for a, b in edges.reshape(-1, 2):
        mid = int((a + b) * step // 2)
        if b - a >= 10 and mid - cuts[-1] >= sr and len(x) - mid >= sr:
            cuts.append(mid)
    return cuts + [len(x)]


def review(args):
    from pathlib import Path

    out = args.output
    root = Path(json.loads((out / "source.json").read_text(encoding="utf8")))
    report = json.loads((out / "audit.json").read_text(encoding="utf8"))
    choices = args.slice + args.exclude + args.keep
    if len(choices) != len(set(choices)) or set(choices) - report.keys():
        raise ValueError("Use one decision per audited relative filename")
    # Link chapters through shared recordings, including transitive duplicates.
    parent = {}

    def find(key):
        while key != parent.setdefault(key, key):
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    for name, row in report.items():
        if "/" in name and "sha256" in row:
            a, b = sorted([find("z:" + name.split("/")[0]), find(row["sha256"])])
            parent[b] = a
    items = []
    totals = dict(train=0.0, val=0.0, test=0.0)
    for name, row in report.items():
        if name in args.exclude:
            continue
        flags = row["flags"]
        if "decode" in flags:
            if name in choices:
                raise ValueError("Cannot use damaged audio: " + name)
            continue
        if (
            not (root / name).resolve().is_relative_to(root.resolve())
            or Path(name).is_absolute()
            or ".." in Path(name).parts
        ):
            raise ValueError("Invalid source path, repeat audit")
        cuts = [0, round(row["seconds"] * row["sr"])]
        x, sr = sf.read(root / name, dtype="float32", always_2d=True)
        if (
            hashlib.sha256(x.tobytes()).hexdigest() != row["sha256"]
            or sr != row["sr"]
            or x.shape[1] != row["channels"]
        ):
            raise ValueError("Source changed, repeat audit: " + name)
        for flag in flags:
            target = out / "listen" / flag / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, target)
        if name in args.slice:
            cuts = boundaries(x, sr)
        group = find(row["sha256"])
        bucket = int(group[:8], 16) % 10
        split = "train" if bucket < 8 else "val" if bucket == 8 else "test"
        for start, end in zip(cuts, cuts[1:]):
            info = measure(x[start:end], sr) if len(cuts) > 2 else row
            label = "review" if info["flags"] and name not in args.keep else split
            items.append(
                dict(
                    source=name,
                    start=start,
                    end=end,
                    split=label,
                    flags=info["flags"],
                    active=info["active"],
                )
            )
            if label in totals:
                totals[label] += info["active"]
    save(
        out / "manifest.json",
        dict(items=items, excluded=args.exclude, active_seconds=totals),
    )
