"""Route Japanese syllables between role-matched V6 and Whisper/NSF heads."""

import numpy as np
from scipy.signal import resample_poly

RATE = 44100


def tokens(wave, model):
    from .phones import recognize
    from .v6_lyrics import SYMBOLS

    audio = resample_poly(wave, 160, 441)
    result = []
    for start in range(0, len(audio), 384000):
        chunk = audio[start : start + 384000]
        if len(chunk) < 400:
            break
        times, ids = recognize(chunk, model)
        result.extend(
            (float(t + start / 16000), SYMBOLS[i].lower())
            for t, i in zip(times, ids)
            if i < 46
        )
    return result


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a):
        prev = row
        row = [i + 1]
        for j, y in enumerate(b):
            row.append(min(prev[j] + (x != y), prev[j + 1] + 1, row[-1] + 1))
    return row[-1]


def plan(ref, tracks, duration):
    # CTC peaks mark releases. Keep a consonant and its adjacent vowel together.
    cuts = [0.0]
    for (a, _), (b, _) in zip(ref, ref[1:]):
        if b - a >= 0.115:
            if b - a > 0.8:
                cuts.append(a + 0.53)
            cuts.append(b - min(0.075, (b - a) * 0.48))
    cuts.append(duration)
    cuts = np.array(sorted(set(cuts)))

    def sections(seq):
        groups = [[] for _ in range(len(cuts) - 1)]
        for t, s in seq:
            groups[
                min(len(groups) - 1, np.searchsorted(cuts, t, side="right") - 1)
            ].append(s)
        return groups

    target = sections(ref)
    costs = np.array(
        [[distance(a, b) for a, b in zip(target, sections(track))] for track in tracks]
    )
    chosen = np.argmin(costs, axis=0)
    return [
        (float(a), float(b), int(k)) for a, b, k in zip(cuts, cuts[1:], chosen) if k
    ]


def render(tracks, spans):
    if any(x.shape != tracks[0].shape for x in tracks):
        raise ValueError("Unaligned decoder outputs")
    labels = np.zeros(len(tracks[0]), dtype=np.int8)
    for a, b, k in spans:
        labels[round(a * RATE) : round(b * RATE)] = k
    result = tracks[0].copy()
    for k, y in enumerate(tracks[1:], 1):
        mask = labels == k
        result[mask] = y[mask]
    for i in np.flatnonzero(np.diff(labels)) + 1:
        lo = max(0, i - 660)
        hi = min(len(labels), i + 660)
        angle = np.linspace(0, np.pi / 2, hi - lo)
        result[lo:hi] = tracks[labels[i - 1]][lo:hi] * np.cos(angle) + tracks[
            labels[i]
        ][lo:hi] * np.sin(angle)
    return result / max(1.0, np.max(abs(result)) / 0.97)


def choose(ref, sequences, duration):
    def line(seq, a, b):
        return [s for t, s in seq if a <= t < b]

    spans = []
    for a in range(0, int(np.ceil(duration)), 24):
        b = min(a + 24, duration)
        target = line(ref, a, b)
        if not target:
            continue
        costs = [distance(target, line(seq, a, b)) for seq in sequences]
        idx = int(np.argmin(costs))

        if idx:
            spans.append((a, b, idx))
    return spans


def route(dry, primary, whisper, direct, model):
    """Use only symbolic timing from the source. All waveforms come from the target."""
    duration = len(dry) / RATE
    ref = tokens(dry, model)
    if not ref:
        return primary
    waves = [primary, whisper, direct]
    codes = []

    def score(wave):
        seq = tokens(wave, model)
        codes.append(seq)
        print(
            "日语音素差异",
            distance([v for _, v in ref], [v for _, v in seq]),
            "/",
            len(ref),
            flush=True,
        )

    for wave in waves:
        score(wave)

    def merge(order):
        spans = plan(ref, [codes[i] for i in order], duration)
        wave = render([waves[i] for i in order], spans)
        waves.append(wave)
        score(wave)

    merge([0, 1, 2])
    merge([1, 0, 2])
    merge([3, 4, 1, 0, 2])
    merge([4, 3, 0, 2, 1])
    order = [0, 3, 5, 6, 4, 1, 2]
    spans = choose(ref, [codes[i] for i in order], duration)
    result = render([waves[i] for i in order], spans)
    score(result)
    goal = [v for _, v in ref]
    # If a join damaged a phone, fall back to the best intact rendering.
    return [*waves, result][
        min(range(len(codes)), key=lambda i: distance(goal, [v for _, v in codes[i]]))
    ]


def attach(v6, nsf, output):
    """Create an independent dual decoder bundle from the same speaker's weights."""
    import json
    import hashlib
    import shutil
    from pathlib import Path
    from tempfile import TemporaryDirectory
    from .features import verify

    profile = json.loads((v6 / "v6-role.json").read_text(encoding="utf8"))
    meta = json.loads((nsf / "voice.json").read_text(encoding="utf8"))
    if (
        profile.get("format") != "independent-v1"
        or profile["voice"] != meta["voice"]
        or meta["model"] != "nsf-v1"
    ):
        raise ValueError("需要同名角色的独立 V6 和完整 V3.6 模型")
    if output.exists():
        raise FileExistsError(output)
    verify(v6 / "v6.pt", profile["checkpoint_sha256"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        bundle = Path(tmp) / "role"
        bundle.mkdir()
        for f in ("v6.pt", "v6.json", "base.json", "generator.ts"):
            shutil.copyfile(v6 / f, bundle / f)
        head = bundle / "whisper"
        head.mkdir()
        for f in ("best.pt", "bank.pt", "diffusion.pt", "voice.json"):
            if f in ("best.pt", "bank.pt"):
                verify(nsf / f, meta["sha256"][f])
            shutil.copyfile(nsf / f, head / f)
        profile["diction"] = "whisper-nsf-v1"
        profile["whisper_sha256"] = {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in head.iterdir()
        }
        (bundle / "v6-role.json").write_text(
            json.dumps(profile, ensure_ascii=False, indent=2), encoding="utf8"
        )
        bundle.rename(output)


def dual_decode(primary, dry, bundle, models, device, shift, repair):
    import json
    import torch
    from . import nsf, diffusion
    from .features import verify

    head = bundle / "whisper"
    profile = json.loads((bundle / "v6-role.json").read_text(encoding="utf8"))
    for f in ("voice.json", "best.pt", "bank.pt", "diffusion.pt"):
        verify(head / f, profile["whisper_sha256"][f])
    meta = json.loads((head / "voice.json").read_text(encoding="utf8"))
    if meta["voice"] != profile["voice"]:
        raise ValueError("角色不一致")
    vocoder = models.parent / "vocoder/pcnsf2025.oudep"
    nsf.check_vocoder(vocoder)

    def branch(use_bank):
        den = diffusion.load(head / "diffusion.pt", meta, device) if use_bank else None
        result = np.zeros_like(dry)
        for i in range(0, len(dry), 24 * RATE):
            a = max(0, i - RATE)
            stop = min(len(dry), i + 25 * RATE)
            x = dry[a:stop].copy()
            if x.std() < 1e-5:
                continue
            out, _, _ = nsf.synthesize(
                x,
                RATE,
                head,
                device,
                float(use_bank),
                repair,
                target_voice=meta["voice"],
                denoiser=den,
                diffusion_steps=8,
                diffusion_strength=0.65 if use_bank else 0,
                semitones=shift,
                shared_models=models,
                shared_vocoder=vocoder,
            )
            if i:
                overlap = min(2 * RATE, len(out))
                w = np.linspace(0, 1, overlap)
                out[:overlap] = result[a : a + overlap] * (1 - w) + out[:overlap] * w
            result[a:stop] = out
        return result

    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if device == "cuda" else []
    ):
        torch.manual_seed(51)
        print("同角色 Whisper 声学解码与日语音素复核", flush=True)
        first = branch(True)
        second = branch(False)
    return route(dry, primary, first, second, models / "ja/model_q4.onnx")
