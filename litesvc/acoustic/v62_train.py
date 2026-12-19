"""Reproducible procedural training. No role files, reference songs or cached embeddings."""

import numpy as np
import torch
from torch.nn import functional as F
from scipy.ndimage import gaussian_filter1d
from .v62_lead import observations, features, LeadJudge, FORMAT, WEIGHTS

VOWELS = np.array(
    [
        [800, 1200, 2600],
        [350, 2200, 3000],
        [370, 950, 2200],
        [520, 1900, 2550],
        [520, 850, 2300],
        [290, 1250, 2400],
    ]
)


def mixture(rng, n=480, mode=None, *, stems=False):
    """Same tract and vowel order, independent notes, staggered syllable boundaries."""
    if mode is None:
        mode = rng.choice(
            ["delay", "sync", "single", "unison", "different"],
            p=[0.58, 0.1, 0.18, 0.07, 0.07],
        )
    delay = (
        int(rng.integers(12, min(n // 2, 265))) if mode in ("delay", "different") else 0
    )
    durations = rng.integers(12, 54, size=n // 12 + 2)
    seq = rng.integers(0, len(VOWELS), size=len(durations))
    if rng.random() < 0.16:
        seq[:] = seq[0]
    scale = rng.uniform(0.82, 1.24)
    base = rng.uniform(90, 420)
    ends = np.cumsum(durations)
    start = rng.integers(0, 20)
    end = n - int(delay * rng.uniform(0.3, 1.1)) - rng.integers(0, 20)
    time = np.arange(n)
    notes = rng.integers(-6, 7, size=len(seq))
    gain = rng.uniform(0.23, 1.0, size=len(seq))
    gain[rng.random(len(seq)) < 0.11] = 0.0

    def voice(backing):
        offset = delay if backing else 0
        t = time - offset
        if backing and delay:
            t = t + np.rint(np.sin(time / 54) * rng.uniform(-7, 7)).astype(int)
        ix = np.searchsorted(ends, t)
        valid = (t >= start) & (t < end)
        note = notes[ix].astype(float)
        if backing and mode != "unison":
            note += rng.choice([-7, -5, -4, -3, 3, 4, 5, 7], len(seq))[ix]
        freq = base * np.exp2(
            (note + rng.uniform(0.08, 0.45) * np.sin(time * rng.uniform(0.23, 0.4)))
            / 12
        )
        freq = gaussian_filter1d(freq, rng.uniform(0.7, 2.3)).clip(70, 900)
        amp = gain[ix] * valid * (0.35 + 0.65 * np.minimum(1, np.abs(t - ends[ix]) / 3))
        amp = gaussian_filter1d(amp, 1.35)
        vowels = (
            seq[ix]
            if mode != "different" or not backing
            else rng.integers(0, len(VOWELS), len(seq))[ix]
        )
        formants = gaussian_filter1d(VOWELS[vowels] * scale, 2, axis=0)
        pos = np.arange(n * 160) / 160
        phase = np.cumsum(np.interp(pos, time, freq) * 2 * np.pi / 16000)
        wave = np.zeros(len(pos))
        slope = rng.uniform(0.65, 1.55)
        for k in range(1, 18):
            hz = freq * k
            resonance = np.exp(-0.5 * ((hz[:, None] - formants) / [100, 160, 240]) ** 2)
            strength = (
                (0.45 + resonance @ [3.0, 2.0, 1.3]) * amp / k**slope * (hz < 7600)
            )
            wave += np.sin(k * phase + rng.uniform(0, 6.28)) * np.interp(
                pos, time, strength
            )
        return wave, np.where(amp > 0.035, freq, 0.0)

    lead, f = voice(False)
    other, g = voice(True)
    if mode == "single":
        other[:] = 0
        g[:] = 0
    if stems:
        return lead, f, other, g
    mix = lead + other * 10 ** (rng.uniform(-17, 1) / 20)
    for _ in range(3):
        shift = rng.integers(240, 2300)
        mix[shift:] += mix[:-shift] * rng.uniform(0.01, 0.15)
    mix += rng.normal(size=len(mix)) * rng.uniform(0.0001, 0.022)
    return (mix / np.max(abs(mix)) * 0.8).astype(np.float32), f, g


def sample(rng):
    x, f, g = mixture(rng)
    obs = observations(x, len(f))
    hz = obs[0]

    def near(ref):
        return abs(np.log2(hz / np.maximum(ref[:, None], 1))) < 0.085

    target = np.where(near(f), 1, np.where(near(g), 2, 0))
    return torch.from_numpy(features(obs)), torch.from_numpy(target)


def fit(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(3)
    rng = np.random.default_rng(args.seed)
    target = args.models / WEIGHTS
    if target.exists():
        raise FileExistsError(target)
    model = LeadJudge()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.steps)
    valid = [sample(rng) for _ in range(48)]
    vx, vy = [torch.stack(z) for z in zip(*valid)]
    pool = []
    for i in range(args.examples):
        pool.append(sample(rng))
        if (i + 1) % 64 == 0:
            print("procedural mixtures", i + 1, flush=True)
    x, y = [torch.stack(z) for z in zip(*pool)]
    best = np.inf
    for step in range(1, args.steps + 1):
        idx = torch.randint(len(x), (16,))
        model.train()
        logits = model(x[idx])
        loss = F.cross_entropy(
            logits.flatten(0, 2), y[idx].flatten(), weight=torch.tensor([1.0, 1.0, 2.0])
        )
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
        opt.step()
        sched.step()
        if step % 50 == 0 or step == args.steps:
            model.eval()
            with torch.no_grad():
                pred = model(vx)
                val = F.cross_entropy(pred.flatten(0, 2), vy.flatten()).item()
                confusion = torch.bincount(
                    (vy * 3 + pred.argmax(-1)).flatten(), minlength=9
                ).reshape(3, 3)
                print(step, val, confusion.tolist(), flush=True)
                if val < best:
                    best = val
                    state = dict(
                        format=FORMAT,
                        weights={k: v.clone() for k, v in model.state_dict().items()},
                        validation=val,
                        confusion=confusion,
                        seed=args.seed,
                        examples=args.examples,
                        step=step,
                    )
    args.models.mkdir(exist_ok=True, parents=True)
    with target.open("xb") as stream:
        torch.save(state, stream)
