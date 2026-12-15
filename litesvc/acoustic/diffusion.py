"""Single-voice conditional shallow diffusion over normalized Mel residuals."""

import json
import math
import random
import time

import torch
from torch import nn
from torch.nn import functional as F

from . import nsf
from .features import verify

SIZE = 96
SCALE = 0.7
DEPTH = 440


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def validate(expected, actual):
    if expected["voice"] != actual["voice"] or any(
        expected["sha256"][k] != actual["sha256"][k] for k in ("best.pt", "bank.pt")
    ):
        raise ValueError("Diffusion voice, model or dictionary mismatch")


class Layer(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.conv = nn.Conv1d(width, 2 * width, 3, padding=dilation, dilation=dilation)
        self.out = nn.Conv1d(width, width, 1)
        self.norm = nn.GroupNorm(8, width)

    def forward(self, x, condition):
        a, b = self.conv(self.norm(x) + condition).chunk(2, 1)
        return x + self.out(a.tanh() * b.sigmoid()) * 0.3


class Denoiser(nn.Module):
    def __init__(self, width=384, layers=20):
        super().__init__()
        self.register_buffer("freq", torch.logspace(0, 2, 32))
        self.time = nn.Sequential(
            nn.Linear(64, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.embed = nn.Conv1d(387, width, 1)
        self.start = nn.Conv1d(128, width, 1)
        self.layers = nn.ModuleList(Layer(width, 2 ** (i % 5)) for i in range(layers))
        self.end = nn.Sequential(
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, 128, 1)
        )
        nn.init.zeros_(self.end[-1].weight)
        nn.init.zeros_(self.end[-1].bias)

    def forward(self, x, t, mel, ctrl, codes):
        phase = t[:, None] * self.freq[None] * math.pi / 1000
        emb = self.time(torch.cat([phase.sin(), phase.cos()], 1))
        features = torch.cat([(mel + 5) / 3, ctrl, codes * math.sqrt(128)], -1)
        condition = self.embed(features.transpose(1, 2)) + emb[:, :, None]
        h = self.start(x.transpose(1, 2))
        for layer in self.layers:
            h = layer(h, condition)
        return self.end(h).transpose(1, 2).float()


def schedule(t):
    angle = t[:, None, None] * (math.pi / 2000)
    return angle.cos(), angle.sin()


@torch.no_grad()
def refine(net, mel, ctrl, codes, steps=8, depth=DEPTH, strength=0.65, seed=350):
    if not 1 <= steps <= depth <= DEPTH or not 0 <= strength <= 1:
        raise ValueError("Invalid shallow diffusion settings")
    if not strength:
        return mel
    device = next(net.parameters()).device
    m, c, z = [v.to(device) for v in (mel, ctrl, codes)]
    squeeze = m.ndim == 2
    if squeeze:
        m, c, z = [v.unsqueeze(0) for v in (m, c, z)]
    # The start point is a noisy copy of the coarse prediction, i.e. zero residual.
    rng = torch.Generator(device=device).manual_seed(seed)
    noise = torch.randn(m.shape, generator=rng, device=device)
    times = torch.linspace(depth, 0, steps + 1, device=device).round()
    x = torch.cat([noise, -noise]) * schedule(times[:1])[1]
    cond = [v.repeat(2, 1, 1) for v in (m, c, z)]
    for i in range(steps):
        t = times[i].expand(len(x))
        a, s = schedule(t)
        na, ns = schedule(times[i + 1 : i + 2])
        clean = net(x, t, *cond).clamp(-3, 3)
        eps = (x - a * clean) / s
        x = na * clean + ns * eps
    # Opposite noise pairs reduce incoherent frame changes in sustained notes.
    delta = (x[: len(m)] + x[len(m) :]) * (0.5 * SCALE)
    delta = delta.clamp(-0.65, 0.65)
    smooth = F.avg_pool1d(
        delta.transpose(1, 2), 3, 1, 1, count_include_pad=False
    ).transpose(1, 2)
    delta = torch.lerp(delta, smooth, c[:, :, 1:2] * 0.5)
    gate = ((c[:, :, 2:3] + 7) / 3).clamp(0, 1)
    out = m + strength * gate * delta
    if not torch.isfinite(out).all():
        raise ValueError("Nonfinite diffusion output")
    return (out[0] if squeeze else out).to(mel.device)


def load(path, cfg, device):
    ck = read(path)
    validate(cfg, ck)
    net = Denoiser()
    net.load_state_dict(ck["weights"])
    return net.to(device).eval()


@torch.no_grad()
def prepare(model, rows, bank, device, exclude_self=False):
    result = []
    offset = 0
    for row in rows:
        keys = bank
        if exclude_self:
            # The NSF bank concatenates every second active frame, in train order.
            end = offset + int((row["rms"][::2] > 0.002).sum())
            keys = torch.cat([bank[:offset], bank[end:]])
            offset = end
        if len(row["mel"]) < SIZE:
            continue
        c = nsf.conditioning(row["f0"], row["rms"]).to(device)
        z = model.encode(row["units"][0].float().to(device))
        z = nsf.retrieve(z, c[:, 1], keys, 1.0, voiced_only=True)
        m = model.decode(z[None], c[None], torch.ones_like(c[None, :, :1]))[0]
        result.append((m, c, z, row["mel"].float().to(device)))
    if exclude_self and offset != len(bank):
        raise ValueError("Dictionary and training frame counts differ")
    return result


def sample(data, rng, n):
    crops = []
    for row in rng.choices(data, k=n):
        a = rng.randrange(len(row[0]) - SIZE + 1)
        crops.append(tuple(x[a : a + SIZE] for x in row))
    return [torch.stack(x) for x in zip(*crops)]


@torch.no_grad()
def evaluate(net, batch):
    m, c, z, y = batch
    pred = refine(net, m, c, z, steps=8)

    def score(x):
        err = x - y
        return [float(err.abs().mean()), float(err.diff(dim=1).abs().mean())]

    return dict(base=score(m), diffusion=score(pred))


def train(args):
    start = time.monotonic()
    b = args.model / "bundle"
    cfg = json.loads((b / "voice.json").read_text(encoding="utf8"))
    ident = json.loads((args.model / "training.json").read_text(encoding="utf8"))[
        "identity"
    ]
    if cfg["voice"] != args.voice or ident["voice"] != args.voice:
        raise ValueError("Diffusion voice mismatch")
    if args.output.exists() or args.steps < 1 or args.batch_size < 1:
        raise ValueError("Need a fresh directory, positive steps and batch size")
    for k in ("bank.pt", "best.pt"):
        verify(b / k, cfg["sha256"][k])
    verify(args.views, ident["views"])
    previous = read(args.resume) if args.resume else None
    offset = 0
    if previous is not None:
        validate(cfg, previous)
        if (
            "optimizer" not in previous
            or previous.get("views", ident["views"]) != ident["views"]
        ):
            raise ValueError("Need last.pt with matching dialogue and optimizer")
        offset = previous["step"]
    torch.set_num_threads(3)
    torch.manual_seed(35 + offset)
    rng = random.Random(35 + offset)
    device = args.device
    cuda = device == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = True
    rows = read(args.views)
    train_rows = [r for r in rows if r["split"] == "train" and len(r["mel"]) >= SIZE]
    val_rows = [r for r in rows if r["split"] == "val" and len(r["mel"]) >= SIZE]
    if (
        not train_rows
        or not val_rows
        or {r["digest"] for r in train_rows} & {r["digest"] for r in val_rows}
    ):
        raise ValueError("Need separate train and validation dialogue")
    model = (
        nsf.Singer.from_weights(b / "best.pt").eval().requires_grad_(False).to(device)
    )
    bank = read(b / "bank.pt").float().to(device)
    train_data = prepare(
        model,
        [r for r in rows if r["split"] == "train"],
        bank,
        device,
        exclude_self=True,
    )
    val = sample(prepare(model, val_rows, bank, device), random.Random(73), 24)
    del model, bank, rows
    net = Denoiser().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0002, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    if previous is not None:
        net.load_state_dict(previous["weights"])
        opt.load_state_dict(previous["optimizer"])
        if cuda and previous.get("scaler"):
            scaler.load_state_dict(previous["scaler"])
        del previous
    args.output.mkdir(parents=True)
    report = dict(
        voice=args.voice,
        sha256=cfg["sha256"],
        views=ident["views"],
        parameters=sum(p.numel() for p in net.parameters()),
        train=len(train_data),
        val=len(val_rows),
        steps=args.steps,
        start_step=offset,
        batch=args.batch_size,
        depth=DEPTH,
        history=[],
    )
    print(args.voice, report["parameters"], len(train_data), len(val_rows), flush=True)
    best = math.inf
    for i in range(1, args.steps + 1):
        net.train()
        m, c, z, y = sample(train_data, rng, args.batch_size)
        t = torch.randint(1, DEPTH + 1, (len(y),), device=device)
        # Include the actual synthesis starting distribution in every batch.
        anchors = (len(y) + 1) // 2 if len(y) > 1 else i % 2
        t[:anchors] = DEPTH
        a, s = schedule(t)
        clean = ((y - m) / SCALE).clamp(-4, 4)
        signal = a * clean
        signal[:anchors] = 0
        noisy = signal + s * torch.randn_like(clean)
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]["lr"] = (
            2e-4
            * min(i / 40, 1)
            * (0.25 + 0.75 * math.cos(math.pi * i / (2 * args.steps)) ** 2)
        )
        with torch.autocast(device_type=device, enabled=cuda):
            pred = net(noisy, t, m, c, z)
        err = pred - clean
        loss = (
            F.smooth_l1_loss(pred, clean, beta=0.35)
            + 0.25 * err.diff(dim=1).abs().mean()
            + 0.06 * pred.diff(n=2, dim=1).abs().mean()
        )
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        scaler.step(opt)
        scaler.update()
        if i % 100 == 0 or i == args.steps or i == 20:
            net.eval()
            score = evaluate(net, val)
            entry = dict(
                step=offset + i,
                loss=float(loss.detach()),
                seconds=round(time.monotonic() - start, 2),
                **score,
            )
            report["history"].append(entry)
            print(entry, flush=True)
            metric = score["diffusion"][0] + 0.25 * score["diffusion"][1]
            if metric < best:
                best = metric
                report["best_step"] = offset + i
                torch.save(
                    dict(
                        voice=args.voice,
                        sha256=cfg["sha256"],
                        step=offset + i,
                        weights=net.state_dict(),
                    ),
                    args.output / "best.pt",
                )
    report.update(
        seconds=time.monotonic() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if cuda else 0,
    )
    torch.save(
        dict(
            weights=net.state_dict(),
            optimizer=opt.state_dict(),
            scaler=scaler.state_dict(),
            step=offset + args.steps,
            views=ident["views"],
            voice=args.voice,
            sha256=cfg["sha256"],
        ),
        args.output / "last.pt",
    )
    (args.output / "training.json").write_text(json.dumps(report, indent=2))
