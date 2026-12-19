"""Synthetic lead endpoints, overlapping repeats and stereo effect tails."""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from torch.nn import functional as F
from . import v62_lead, v63_activity as act
from .v62_train import mixture
from .v6_pitch import runs


def example(rng, n=480):
    mode = rng.choice(
        ["delay", "different", "single", "sync", "unison"],
        p=[0.49, 0.09, 0.22, 0.12, 0.08],
    )
    lead, f, other, g = mixture(rng, n, mode, stems=True)
    t = np.arange(n)
    u = np.arange(n * 160) / 160

    def envelope(amp):
        return np.interp(u, t, gaussian_filter1d(amp.astype(float), 1.3))

    # Independent stops, a late entry by the next lead, and weak sustained notes.
    alive = np.ones(n)
    offset = rng.integers(100, n - 120)
    release = rng.integers(3, 27)
    length = rng.integers(15, 100)
    alive[offset : offset + length] = 0
    alive[offset - release : offset] = np.linspace(1, rng.uniform(0.04, 0.65), release)
    if rng.random() < 0.6:
        alive[-rng.integers(15, 100) :] = 0
    alive *= np.exp(
        np.interp(t, np.arange(0, n, 40), rng.uniform(-1.0, 0.4, len(t[::40])))
    )
    lead *= envelope(alive)
    f[alive == 0] = 0
    if rng.random() < 0.35:
        cut = rng.integers(12, 95)
        other *= envelope(t < n - cut)
        g[-cut:] = 0
    other *= 10 ** (rng.uniform(-15, 1) / 20)
    # Fricatives or inhalations can remain audible without periodic excitation.
    air = np.zeros(n, bool)
    for a, b in runs(f > 0):
        if rng.random() < 0.55:
            air[max(0, a - rng.integers(3, 13)) : a] = True
        if rng.random() < 0.25:
            air[b : b + rng.integers(3, 12)] = True
    air &= f == 0
    breath = np.diff(rng.normal(size=len(lead) + 1))
    lead += envelope(air) * breath * rng.uniform(0.01, 0.13)
    mix = lead + other
    # Decorrelated late field with randomized pre-delay, early reflections and decay.
    size = rng.integers(3200, 28000)
    decay = np.exp(-np.arange(size) / rng.uniform(1000, 6600))
    decay[: rng.integers(180, 1500)] = 0
    wet = rng.uniform(0.03, 0.43)

    def room():
        kernel = decay * rng.normal(size=size)
        kernel /= np.linalg.norm(kernel)
        for _ in range(3):
            kernel[rng.integers(500, 3000)] += rng.uniform(0.05, 0.45)
        return fftconvolve(mix, kernel)[: len(mix)] * wet

    tail = room()
    mid = mix + tail + rng.normal(size=len(mix)) * rng.uniform(0.00001, 0.005)
    side = room() + rng.uniform(-0.35, 0.35) * other + rng.uniform(-0.09, 0.09) * lead
    scale = 0.8 / max(abs(mid).max(), 0.001)
    x = (mid * scale).astype("float32")
    spatial = None if rng.random() < 0.35 else (side * scale).astype("float32")
    labels = np.full(n, act.QUIET)
    reverberant = np.std(tail.reshape(n, -1), axis=1) > 0.002 * abs(mid).max()
    labels[reverberant] = act.ROOM
    labels[g > 0] = act.BACKING
    labels[air] = act.AIR
    for a, b in runs(f > 0):
        labels[a:b] = act.HOLD
        labels[a : min(b, a + 5)] = act.ATTACK
        labels[max(a + 1, b - 8) : b] = act.RELEASE
    return x, spatial, f, g, labels


def sample(rng):
    x, side, f, g, state = example(rng)
    obs = v62_lead.observations(x, len(f))

    def near(ref):
        return abs(np.log2(obs[0] / ref[:, None].clip(1))) < 0.085

    label = np.where(near(f), 1, np.where(near(g), 2, 0))
    inputs = np.column_stack([v62_lead.features(obs), act.evidence(x, side, len(f))])
    return tuple(torch.from_numpy(y) for y in (inputs, label, state))


def fit(args):
    import os
    from concurrent.futures import ThreadPoolExecutor
    from threadpoolctl import threadpool_limits

    if min(args.examples, args.steps) < 1:
        raise ValueError("positive examples and steps required")
    target = args.models / act.WEIGHTS
    if target.exists():
        raise FileExistsError(target)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(3)
    torch.manual_seed(args.seed)
    base = torch.load(
        args.models / v62_lead.WEIGHTS, map_location="cpu", weights_only=True
    )
    if base["format"] != v62_lead.FORMAT:
        raise ValueError("Incompatible base judge")
    model = act.ActivityJudge()
    missing, extra = model.load_state_dict(base["weights"], strict=False)
    if extra or set(missing) != {
        "activity.weight",
        "activity.bias",
        "spatial.weight",
        "spatial.bias",
    }:
        raise ValueError("Incomplete base judge")
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    seeds = np.random.SeedSequence(args.seed).spawn(args.examples + 64)

    def generate(seed):
        return sample(np.random.default_rng(seed))

    print("V6.3", device, "train", args.examples, "validation", 64, flush=True)
    data = []
    with (
        threadpool_limits(limits=1, user_api="blas"),
        ThreadPoolExecutor(max_workers=min(4, os.cpu_count() or 1)) as pool,
    ):
        for i, row in enumerate(pool.map(generate, seeds), 1):
            data.append(row)
            if i % 128 == 0:
                print("samples", i, flush=True)
    x, labels, state = [torch.stack(a).to(device) for a in zip(*data)]
    del data
    weights = torch.tensor([1.0, 1.5, 1.0, 1.6, 1.4, 1.65, 1.0], device=device)
    best = float("inf")
    for step in range(1, args.steps + 1):
        idx = torch.randint(64, len(x), (16,))
        model.train()
        voices, activity = model(x[idx])
        loss = F.cross_entropy(activity.transpose(1, 2), state[idx], weight=weights)
        loss += 0.7 * F.cross_entropy(voices.flatten(0, 2), labels[idx].flatten())
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                z, h = model(x[:64])
                val = (
                    F.cross_entropy(h.transpose(1, 2), state[:64])
                    + 0.7 * F.cross_entropy(z.flatten(0, 2), labels[:64].flatten())
                ).item()
                confusion = (
                    torch.bincount(
                        (state[:64] * 7 + h.argmax(-1)).flatten(), minlength=49
                    )
                    .reshape(7, 7)
                    .cpu()
                )
                print(step, round(val, 4), confusion.diag().tolist(), flush=True)
                if val < best:
                    best = val
                    ckpt = dict(
                        format=act.FORMAT,
                        weights={
                            k: v.detach().cpu().clone()
                            for k, v in model.state_dict().items()
                        },
                        validation=val,
                        confusion=confusion,
                        seed=args.seed,
                        step=step,
                        examples=args.examples,
                    )
    with target.open("xb") as stream:
        torch.save(ckpt, stream)
    print("best", ckpt["step"], best, ckpt["confusion"].tolist(), flush=True)
