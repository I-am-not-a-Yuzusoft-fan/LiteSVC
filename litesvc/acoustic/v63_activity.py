"""Shared lead activity, release and candidate attribution. One frame is 10 ms."""

import numpy as np
import torch
from torch import nn
from scipy.ndimage import maximum_filter1d, uniform_filter1d
from .v62_lead import LeadJudge

FORMAT = "lead-activity-v63-1"
WEIGHTS = "lead-v63.pt"
QUIET, ATTACK, HOLD, RELEASE, AIR, BACKING, ROOM = range(7)


def evidence(mid, side, n):
    """16 kHz mid/side audio. A missing stereo reference has its own flag."""

    def frames(x):
        return x[: n * 160].reshape(n, 160).astype(np.float64)

    def rms(x):
        return np.sqrt(uniform_filter1d((x * x).mean(1), 4).clip(0))

    x = frames(mid)
    amp = rms(x)
    floor = 1e-6
    ref = maximum_filter1d(amp, 301).clip(floor)
    level = np.log((amp / ref).clip(1e-4))
    change = np.diff(level, prepend=level[0])
    noise = rms(np.diff(x, axis=1)) / (amp + floor)
    stereo = side is not None and np.any(side)
    if stereo:
        y = frames(side)
        spread = rms(y) / (amp + floor)
        coherence = uniform_filter1d((x * y).mean(1), 4) / (rms(y) * amp + floor**2)
    else:
        spread = coherence = np.zeros(n)
    return np.stack(
        [
            level,
            change,
            noise,
            spread.clip(0, 3),
            coherence.clip(-1, 1),
            np.full(n, float(stereo)),
            level - uniform_filter1d(level, 51),
            np.diff(uniform_filter1d(level, 15), prepend=level[0]),
        ],
        axis=1,
    ).astype(np.float32)


class ActivityJudge(LeadJudge):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Conv1d(8, 96, 1)
        self.activity = nn.Conv1d(96, 7, 1)
        nn.init.zeros_(self.spatial.weight)
        nn.init.zeros_(self.spatial.bias)

    def forward(self, x):
        y = self.input(x[:, :, :42].transpose(1, 2)) + self.spatial(
            x[:, :, 42:].transpose(1, 2)
        )
        for block in self.blocks:
            y = y + block(y)
        return self.output(y).transpose(1, 2).reshape(
            *x.shape[:2], 2, 3
        ), self.activity(y).transpose(1, 2)


def predict(models, inputs):
    state = torch.load(models / WEIGHTS, weights_only=True, map_location="cpu")
    if state["format"] != FORMAT:
        raise ValueError("Incompatible V6.3 activity judge")
    with torch.random.fork_rng(devices=[]):
        model = ActivityJudge()
    model.load_state_dict(state["weights"])
    model.eval()
    chunks = []
    with torch.inference_mode():
        for i in range(0, len(inputs), 2000):
            left = max(0, i - 300)
            x = torch.from_numpy(inputs[left : i + 2300])[None]
            chunks.append(
                tuple(
                    z[0, i - left : i - left + 2000].softmax(-1).numpy()
                    for z in model(x)
                )
            )
    return tuple(np.concatenate(parts) for parts in zip(*chunks))
