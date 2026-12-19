"""Optional V3.6 articulation training with a single V6.5 RVC output."""

import hashlib
import random

import torch
from torch import nn
from torch.nn import functional as F
from scipy.signal import resample_poly

from . import nsf, nsf_train, v6_content, v6_data, v65_generator

FORMAT = "whisper36-role-units-v1"
FILE = "diction36.pt"


class Diction(nn.Module):
    def __init__(self):
        super().__init__()
        self.phone = nsf.Singer()
        self.blocks = nn.ModuleList(nsf.Block(256, d) for d in (1, 2, 4, 8, 1, 2, 4, 8))
        self.units = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 768))

    def forward(self, views, mask):
        # The Mel teacher and this head share only the normalized content code.
        # No F0, speaking style, source formant or loudness feature enters this head.
        codes = self.phone.encode(views)
        change = F.pad(codes.diff(dim=1), (0, 0, 1, 0))
        h = torch.cat((codes, change), -1) * 128**0.5
        for block in self.blocks:
            h = block(h, mask)
        return self.units(h)

    def predict(self, views, role):
        mask = views.new_ones(*views.shape[:2], 1)
        return self(views, mask) * role.scale + role.centre


def blend(units, predicted, guide, strength=1.0):
    """Bypass retrieval across the onset and the adjacent vowel, retaining sustained notes."""
    core = v65_generator.envelope(guide)
    near = F.max_pool1d(core, 17, 1, 8)
    near = F.avg_pool1d(near, 9, 1, 4, count_include_pad=False)
    amount = (0.60 * near + 0.24 * core) * strength
    active = (guide[..., 1] > 0).unsqueeze(-1)
    return torch.lerp(units, predicted, amount.transpose(1, 2).clamp(0, 0.90) * active)


def signature(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(bundle, digest, device):
    data = torch.load(bundle / FILE, map_location="cpu", weights_only=True)
    if data.get("format") != FORMAT or data.get("checkpoint_sha256") != digest:
        raise ValueError("咬字分支与当前角色包不匹配，请重新训练")
    net = Diction()
    net.load_state_dict(data["weights"], strict=True)
    return net.eval().to(device)


@torch.no_grad()
def prepare(folder, models, device, state):
    enc = v6_data.encoder(models / "small.pt", device)
    filters = nsf.mel_filters().to(device)
    window = torch.hann_window(2048, device=device)
    data = {"train": [], "val": []}
    bank = []
    for i, p in enumerate(sorted(folder.glob("*.pt"))):
        row = torch.load(p, map_location="cpu", weights_only=True)
        train = row["split"] == "train"
        if train:
            bank.append(row["c"])
        y = row["audio"]
        f = row["f"]
        n = len(f)
        # Match frame centres to the RVC 10 ms grid for all three resampled views.
        frames = F.pad(y.to(device)[None], (1024, 1024), mode="reflect").unfold(
            -1, 2048, 441
        )[0, :n]
        target = (torch.fft.rfft(frames * window).abs() @ filters).clamp_min(1e-5).log()
        rms = frames.square().mean(-1).clamp_min(1e-10).sqrt()
        ctrl = nsf.conditioning(f, rms.cpu())
        views = []
        for rate in nsf_train.RATES if train else nsf_train.RATES[:1]:
            raw = resample_poly(y.numpy(), rate, 44100).astype("float32")
            views.append(
                v6_data.semantic(enc, raw, n, separate=True, rate=rate).half().cpu()
            )
        clean = F.interpolate(row["c"].float().T[None], size=n, mode="nearest")[0].T
        data[row["split"]].append(
            (torch.stack(views), ctrl, target.cpu(), clean.half())
        )
        if (i + 1) % 40 == 0:
            print("V3.6 多速率发音视图", i + 1, flush=True)
    if (
        not data["val"]
        or not bank
        or not torch.equal(v6_content.dictionary(bank).half(), state["bank"])
    ):
        raise ValueError("角色与咬字分支必须使用同一份训练集和切分")
    return data


def batch(rows, device, rng=None):
    length = 144
    parts = []
    for x, c, m, y in rows:
        t = max(len(c) - length, 0)
        start = rng.randint(0, t) if rng else t // 2
        index = rng.choice((0, 0, 1, 2)) if rng else 0
        crop = slice(start, start + length)
        parts.append(
            [
                F.pad(v[crop], (0, 0, 0, max(0, length - len(c))))
                for v in (x[index], c, m, torch.ones(len(c), 1), x[0], y)
            ]
        )
    return [torch.stack(x).float().to(device) for x in zip(*parts)]


def fit(folder, models, bundle, device, steps=1600, seed=51):
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    rng = random.Random(seed)
    output = bundle / FILE
    if output.exists():
        raise FileExistsError(output)
    checkpoint = bundle / "v6.pt"
    digest = signature(checkpoint)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if state.get("generator") != v65_generator.FORMAT or steps < 1:
        raise ValueError("V3.6 咬字分支需要 V6.5 独立角色")
    data = prepare(folder, models, device, state)
    net = Diction()
    train = data["train"]
    controls = torch.cat([r[1] for r in train])
    colour = (
        torch.cat([r[2] for r in train]) - controls[:, 2:3] - 0.72 * controls[:, 3:]
    )
    for flag in (0, 1):
        active = (controls[:, 1] == flag) & (controls[:, 2] > -6)
        if active.any():
            net.phone.style[flag] = colour[active].mean(0)
    scale = state["weights"]["role_units.scale"].to(device)
    centre = state["weights"]["role_units.centre"].to(device)
    net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0005)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00002)

    def objective(b):
        views, control, mel, mask, clean, y = b
        loss, _ = nsf_train.objective(net.phone, views, control, mel, mask, clean)
        goal = (y - centre) / scale
        units = net(views, mask)
        err = (units - goal) * mask
        distance = 1 - F.cosine_similarity(units, goal, dim=-1)
        rec = (
            err.abs().mean()
            + 0.45 * err.diff(dim=1).abs().mean()
            + 0.5 * (distance * mask[:, :, 0]).mean()
        )
        return rec + 0.65 * loss

    best = float("inf")
    weights = None
    curve = []
    for step in range(1, steps + 1):
        net.train()
        loss = objective(batch(rng.choices(train, k=12), device, rng))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step % 200 == 0 or step == steps:
            net.eval()
            with torch.no_grad():
                vals = data["val"]
                score = sum(
                    float(objective(batch(vals[i : i + 8], device)))
                    * len(vals[i : i + 8])
                    for i in range(0, len(vals), 8)
                ) / len(vals)
            curve.append([step, score])
            print("V3.6 咬字分支验证", step, score, flush=True)
            if score < best:
                weights = {
                    k: v.detach().cpu().clone() for k, v in net.state_dict().items()
                }
                best = score
    if weights is None or signature(checkpoint) != digest:
        raise ValueError("角色权重已变化或咬字分支未得到有效验证结果")
    from . import v65_transitions

    count = v65_transitions.build(folder, bundle, digest, state["bank"])
    print("角色内辅音到元音过渡", count, flush=True)
    tmp = output.with_suffix(".tmp")
    torch.save(
        dict(
            format=FORMAT,
            checkpoint_sha256=digest,
            weights=weights,
            curve=curve,
            seed=seed,
        ),
        tmp,
    )
    tmp.replace(output)
    return curve
