"""Song-specific temporal articulation adapter and patch discriminator."""

import hashlib
import json
import time
import unicodedata

import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

from . import nsf
from .features import verify

BANDS = (1800, 3200, 5000, 8000, 12000)
WINDOW = 96


def align(words, t, active):
    cues = np.zeros((len(t), 35), dtype=np.float32)
    kept = []
    for w in words:
        start, end, p = w["start"], w["end"], w["probability"]
        text = unicodedata.normalize("NFKC", w["word"]).strip().lower()
        if not text or p < 0.65 or not 0.02 <= end - start <= 1.6:
            continue
        region = (t >= start) & (t < end)
        if not region.any() or active[region].mean() < 0.45:
            continue
        kept.append(w)
        # Stable character features, including kana, without a language-specific lexicon.
        for ch in text:
            i = hashlib.sha256(ch.encode()).digest()[0] % 32
            cues[region, i] += p / len(text)
        cues[region, 32] = p
        cues[region, 33] = (t[region] - start) / (end - start)
        nearby = abs(t - start) < 0.12
        cues[nearby, 34] = np.maximum(
            cues[nearby, 34], p * np.exp(-(((t[nearby] - start) / 0.045) ** 2))
        )
    return cues, kept


def envelope(mel):
    hz = nsf.mel_filters().argmax(0) * nsf.RATE / 2048
    return torch.stack(
        [
            torch.logsumexp(mel[..., (hz >= a) & (hz < b)] * 2, -1) / 2
            for a, b in zip(BANDS, BANDS[1:])
        ],
        -1,
    )


def analyse(wav):
    t, frames, rms = nsf.grid(wav, nsf.RATE)
    filters = nsf.mel_filters()
    win = torch.hann_window(2048)
    mel = torch.cat(
        [
            (torch.fft.rfft(part * win).abs() @ filters).clamp_min(1e-5).log()
            for part in frames.split(1024)
        ]
    )
    return t.numpy(), envelope(mel), rms


def detail(x):
    return x - F.avg_pool1d(
        x.transpose(-1, -2), 13, 1, 6, count_include_pad=False
    ).transpose(-1, -2)


def apply_gain(wav, gain):
    # Filter only the synthetic track. Never blend the lead spectrum or phase.
    win = torch.hann_window(2048)
    wave = torch.from_numpy(wav)
    z = torch.stft(wave, 2048, 512, window=win, return_complex=True)
    bins = np.arange(1025) * nsf.RATE / 2048
    knots = [1300, 2400, 4100, 6400, 9800, 13500]
    weights = torch.tensor(
        np.stack([np.interp(bins, knots, row) for row in np.eye(6)[1:-1]]),
        dtype=torch.float32,
    )
    g = torch.cat([gain[:1], gain, gain[-1:]])
    g = (g[1:] + g[:-1]) * 0.5
    z *= torch.exp(weights.T @ g[: z.size(1)].T)
    y = torch.istft(z, 2048, 512, window=win, length=len(wav)).numpy()
    if not np.isfinite(y).all() or y.std() < 1e-6:
        raise ValueError("Invalid articulation output")
    return y * (0.98 / abs(y).max())


def generator():
    return nn.Sequential(
        nn.Conv1d(45, 96, 5, padding=2),
        nn.SiLU(),
        nn.Conv1d(96, 96, 5, dilation=2, padding=4),
        nn.SiLU(),
        nn.Conv1d(96, 64, 3, padding=1),
        nn.SiLU(),
        nn.Conv1d(64, 4, 1),
        nn.Tanh(),
    )


def fit(mode, features, base, goal, gate, starts, real, args):
    torch.manual_seed(71)
    net = generator().to(args.device)
    critic = nn.Sequential(
        nn.Conv1d(4, 48, 5, padding=2),
        nn.LeakyReLU(0.2),
        nn.Conv1d(48, 64, 5, stride=2, padding=2),
        nn.LeakyReLU(0.2),
        nn.Conv1d(64, 1, 5, padding=2),
    ).to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.001)
    adversary = torch.optim.AdamW(critic.parameters(), lr=0.00025, betas=(0.5, 0.99))
    if mode == "acoustic":
        features = features.clone()
        features[:, 10:] = 0

    def predict(x, g):
        return net(x.transpose(1, 2)).transpose(1, 2) * g * 0.47

    def judge(y):
        return critic(detail(y).transpose(1, 2))

    for i in range(args.steps):
        ids = starts[torch.randint(len(starts), (16,), device=args.device)][
            :, None
        ] + torch.arange(WINDOW, device=args.device)
        gain = predict(features[ids], gate[ids])
        fake = base[ids] + gain
        actual = real[torch.randint(len(real), (16,), device=args.device)]
        if mode == "gan":
            adversary.zero_grad(set_to_none=True)
            disc = (
                F.relu(1 - judge(actual)).mean()
                + F.relu(1 + judge(fake.detach())).mean()
            )
            disc.backward()
            adversary.step()
        optimizer.zero_grad(set_to_none=True)
        error = detail(fake) - detail(goal[ids])
        loss = (
            (error.abs() * (0.2 + gate[ids])).mean()
            + 0.22 * error.diff(dim=1).abs().mean()
            + 0.08 * gain.square().mean()
            + 0.04 * gain.diff(dim=1).abs().mean()
        )
        if mode == "gan":
            critic.requires_grad_(False)
            loss = loss - 0.035 * judge(fake).mean()
            critic.requires_grad_(True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        out = predict(features[None], gate[None])[0].cpu()
        muted = features.clone()
        muted[:, 10:] = 0
        influence = float(
            (predict(muted[None], gate[None])[0].cpu() - out).abs().mean()
        )
    torch.save(
        dict(
            voice=args.voice,
            generator=net.state_dict(),
            critic=critic.state_dict() if mode == "gan" else None,
        ),
        args.output / f"{mode}.pt",
    )
    return out, dict(
        text_delta=influence,
        loss=float(loss.detach()),
        discriminator=float(disc.detach()) if mode == "gan" else None,
    )


def train(args):
    start = time.monotonic()
    torch.set_num_threads(3)
    cfg = json.loads((args.model / "training.json").read_text())
    voice = json.loads((args.model / "bundle/voice.json").read_text())
    if cfg["identity"]["voice"] != args.voice or voice["voice"] != args.voice:
        raise ValueError("Diction voice mismatch")
    verify(args.views, cfg["identity"]["views"])
    if args.steps < 1 or args.output.exists():
        raise ValueError("Need positive steps and a new directory")
    lead, s = sf.read(args.lead, dtype="float32")
    dry, r = sf.read(args.model / "final/dry.wav", dtype="float32")
    if s != r or s != nsf.RATE or lead.ndim != 1 or dry.shape != lead.shape:
        raise ValueError("Need aligned mono vocal tracks at 44100 Hz")
    transcript = json.loads(args.transcript.read_text(encoding="utf8"))
    t, goal, level = analyse(lead)
    _, base, rms = analyse(dry)
    active = level.numpy() > 0.013
    words = [w for seg in transcript["segments"] for w in seg["words"]]
    text, kept = align(words, t, active)
    if not kept:
        raise ValueError("No reliable words aligned to active audio")
    blocked = np.zeros(len(t), dtype=bool)
    metric = np.zeros(len(t), dtype=bool)
    for a in args.holdout:
        blocked |= (t >= a - 0.5) & (t < a + 10.5)
        metric |= (t >= a) & (t < a + 10)
    valid = torch.from_numpy(~blocked).unfold(0, WINDOW, 1).all(1)
    valid &= torch.from_numpy(active).unfold(0, WINDOW, 1).float().mean(1) > 0.6
    starts = valid.nonzero().flatten()
    if not len(starts) or not (metric & active).any():
        raise ValueError("Need disjoint active training and evaluation regions")
    rows = torch.load(args.views, map_location="cpu", weights_only=True)
    real = torch.cat(
        [
            r["mel"].float().unfold(0, WINDOW, WINDOW).transpose(1, 2)
            for r in rows
            if r["split"] == "train" and len(r["mel"]) >= WINDOW
        ]
    )
    real = envelope(real)
    # Only short-time modulation and level changes from the lead, no static formants.
    x = torch.cat(
        [
            detail(base),
            detail(goal),
            detail(torch.stack([level, rms], 1).clamp_min(1e-5).log()),
            torch.from_numpy(text),
        ],
        1,
    )
    gate = ((level - 0.003) / 0.017).clamp(0, 1)[:, None] * (
        (rms - 0.001) / 0.007
    ).clamp(0, 1)[:, None]
    gate *= torch.where(torch.from_numpy(active[:, None]), 1.0, 0.5)
    args.output.mkdir(parents=True)
    inputs = [a.to(args.device) for a in (x, base, goal, gate, starts, real)]
    result = dict(
        voice=args.voice,
        words=len(words),
        kept=len(kept),
        steps=args.steps,
        windows=len(starts),
        holdout=args.holdout,
        variants={},
    )
    (args.output / "aligned.json").write_text(
        json.dumps(kept, ensure_ascii=False), encoding="utf8"
    )
    idx = torch.from_numpy(metric & active)
    for mode in ("base", "acoustic", "text", "gan"):
        info = {}
        measured = base
        if mode != "base":
            gain, info = fit(mode, *inputs, args)
            y = apply_gain(dry, gain)
            sf.write(args.output / f"{mode}.wav", y, s, subtype="PCM_24")
            measured = analyse(y)[1]
        info["attack_error"] = float(
            (detail(measured) - detail(goal))[idx].abs().mean()
        )
        result["variants"][mode] = info
        print(mode, info, flush=True)
    result["seconds"] = time.monotonic() - start
    (args.output / "scores.json").write_text(json.dumps(result, indent=2))
