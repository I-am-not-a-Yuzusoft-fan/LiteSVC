"""Optional singer-specific V3.6 adapter. No audio is stored in inference weights."""

import json
import math
import time

import numpy as np
from scipy.ndimage import gaussian_filter1d as smooth
from scipy.signal import butter, sosfiltfilt
import torch
from torch import nn
from torch.nn import functional as F
from . import nsf, target
from .features import verify

FPS = nsf.RATE / nsf.HOP
HEADS = 4
BANDS = 16


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def identity(cfg):
    return (cfg["voice"], cfg["sha256"]["best.pt"], cfg["sha256"]["bank.pt"])


def split_contour(signal):
    """Separate slow note or energy movement from faster performance detail."""
    if len(signal) < 24:
        return signal.copy(), np.zeros_like(signal)
    slow = sosfiltfilt(butter(3, 3.5, fs=FPS, output="sos"), signal)
    return slow, signal - slow


def describe(f0, rms, codes):
    f = f0.cpu().numpy()
    e = rms.cpu().numpy()
    valid = (f > 80) & (e > 0.006)
    frames = np.arange(len(f))
    p = np.zeros(len(f))
    if valid.any():
        p = 1200 * np.log2(np.interp(frames, frames[valid], f[valid]) / 320)
    note, bend = split_contour(p)
    level, detail = split_contour(e)
    level = level.clip(0.006)
    bend = smooth(bend, 1).clip(-95, 95)
    detail = (smooth(detail, 1) / level).clip(-0.65, 0.65)
    voiced = smooth(valid.astype(float), 4)
    slope = np.gradient(note) if len(note) > 1 else np.zeros_like(note)
    stable = np.exp(-smooth(abs(slope), 6) / 13) * voiced
    age = frames - np.maximum.accumulate(np.where(valid, -100, frames))
    left = (
        np.minimum.accumulate(np.where(valid, len(f) + 100, frames)[::-1])[::-1]
        - frames
    )
    attack = np.exp(-age / 8)
    release = np.exp(-left / 10)
    loud = np.log(level)
    rise = np.gradient(loud) if len(loud) > 1 else np.zeros_like(loud)
    attrs = np.stack(
        [
            note / 600,
            (loud + 2.5) / 1.4,
            rise * 9,
            slope / 20,
            attack * 2,
            release * 2,
            stable * 2,
            smooth(abs(slope), 9) / 20,
        ],
        axis=1,
    ).clip(-3, 3)
    gates = np.stack(
        [
            np.full(len(f), 0.4),
            attack + np.maximum(rise, 0) * 2,
            (0.15 + stable) * (1 - attack) * (1 - release),
            release + np.maximum(-rise, 0) * 2,
        ],
        axis=1,
    )
    gates /= gates.sum(1, keepdims=True)
    fast = np.stack(
        [
            bend / 100,
            detail,
            smooth(bend**2, 9).clip(0) ** 0.5 / 100,
            smooth(detail**2, 9).clip(0) ** 0.5,
        ],
        axis=1,
    )
    x = torch.cat([codes.detach().cpu() * 6, torch.Tensor(attrs)], dim=1)
    return x, torch.Tensor(gates), torch.Tensor(fast), valid, stable


def contrastive(z, labels, temperature=0.12):
    """Each other clip in the same class is a positive, never the clip itself."""
    mask = torch.eye(len(z), device=z.device, dtype=torch.bool)
    pos = (labels[:, None] == labels[None, :]) & ~mask
    logits = (z @ z.T / temperature).masked_fill(mask, -torch.inf)
    return -(
        logits.log_softmax(1).masked_fill(~pos, 0).sum(1) / pos.sum(1).clamp_min(1)
    ).mean()


class StyleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(40, 96), nn.SiLU(), nn.Linear(96, 32))
        self.project = nn.Sequential(
            nn.Linear(136, 160), nn.SiLU(), nn.Linear(160, HEADS * 32 * 2)
        )
        self.predict = nn.Sequential(
            nn.Linear(32 + 8 + 20, 64), nn.SiLU(), nn.Linear(64, 20)
        )
        self.register_buffer(
            "focus",
            torch.tensor(
                [
                    [1.8, 0.8, 0.2, 0.2, 0.2, 0.2, 0.3, 0],
                    [0.6, 0.3, 1.0, 0.5, 1.4, 0.2, 0.2, 0.2],
                    [1.0, 0.5, 0.2, 0.4, 0.1, 0.1, 1.0, 0.4],
                    [0.6, 0.4, 1.0, 0.5, 0.2, 1.4, 0.2, 0.2],
                ]
            ),
        )

    def styles(self, descriptors):
        return F.normalize(self.embed(descriptors), dim=-1)

    def project_qk(self, x):
        return F.normalize(self.project(x).view(-1, 2, HEADS, 32), dim=-1).permute(
            1, 2, 0, 3
        )

    def forward(self, x, g, query_style, mem, clip_ids=None):
        keys, values, owners, embeddings = mem
        q = self.project_qk(x)[0]
        k = self.project_qk(keys)[1]
        score = 12 * (q @ k.transpose(1, 2))
        a = x[:, 128:] * self.focus[:, None]
        b = keys[:, 128:] * self.focus[:, None]
        score = score + a @ b.transpose(1, 2) - 0.5 * b.square().sum(-1)[:, None]
        score = score + 4 * (query_style @ embeddings.T)[:, owners]
        if clip_ids is not None:
            score = score.masked_fill(clip_ids[:, None] == owners[None, :], -torch.inf)
        heads = score.softmax(-1) @ values
        context = (heads.transpose(0, 1) * g[:, :, None]).sum(1)
        y = context + 0.22 * self.predict(
            torch.cat([query_style, x[:, 128:], context], 1)
        )
        return y


@torch.no_grad()
def examples(bundle, rows, labels, device):
    model = nsf.Singer.from_weights(bundle / "best.pt").eval().to(device)
    bank = (
        torch.load(bundle / "bank.pt", map_location="cpu", weights_only=True)
        .float()
        .to(device)
    )
    offset = 0
    result = []
    for row in rows:
        if row["split"] != "train":
            continue
        active = row["rms"][::2] > 0.002
        end = offset + int(active.sum())
        label = labels.get(row["digest"])
        if label is not None:
            f, r = row["f0"], row["rms"]
            z = model.encode(row["units"][0].float().to(device))
            x, g, fast, v, _ = describe(f, r, z)
            ids = np.flatnonzero(v & (r.numpy() > 0.018))[::2]
            if len(ids) < 32:
                raise ValueError("Each labelled clip needs more voiced singing")
            c = nsf.conditioning(f, r).to(device)
            # Exclude this whole clip from retrieval when building supervision.
            other = torch.cat([bank[:offset], bank[end:]])
            codes = nsf.retrieve(z, c[:, 1], other, 1.0, voiced_only=True)
            m = model.decode(codes[None], c[None], torch.ones_like(c[None, :, :1]))[0]
            base = target.calibrate(m.cpu(), c, model.style, r)
            err = (row["mel"] - base).reshape(len(f), BANDS, 8).mean(-1)
            err -= err[:, 2:12].mean(1, keepdim=True)
            env = torch.Tensor(smooth(err.numpy(), 3, axis=0)).clip(-1.4, 1.4)
            y = torch.cat([env, fast], 1)[ids]
            result.append((label, x[ids], g[ids], y))
        offset = end
    if offset != len(bank):
        raise ValueError("Mismatched code dictionary")
    return result


def check_labels(rows, labels):
    if not isinstance(labels, dict) or any(
        not isinstance(v, str) or not v.strip() for v in labels.values()
    ):
        raise ValueError(
            "Provide a JSON object mapping clip digests to nonempty style names"
        )
    names = sorted(set(labels.values()))
    if len(names) < 2 or any(list(labels.values()).count(n) < 3 for n in names):
        raise ValueError("Need at least two styles and three separate clips per style")
    found = [r["digest"] for r in rows if r["digest"] in labels]
    if sorted(found) != sorted(labels) or any(
        r["digest"] in labels and r["split"] != "train" for r in rows
    ):
        raise ValueError("Each labelled digest must occur once and only in training")
    return names


def train(args):
    start = time.monotonic()
    if args.steps < 1 or args.output.exists():
        raise ValueError("Need positive steps and a new output")
    torch.manual_seed(36)
    torch.set_num_threads(3)
    b = args.model / "bundle"
    cfg = read(b / "voice.json")
    ident = read(args.model / "training.json")["identity"]
    if cfg["voice"] != args.voice or ident["voice"] != args.voice:
        raise ValueError("Style voice mismatch")
    for key in ("best.pt", "bank.pt"):
        verify(b / key, cfg["sha256"][key])
    verify(args.views, ident["views"])
    rows = torch.load(args.views, map_location="cpu", weights_only=True)
    labels = read(args.labels)
    names = check_labels(rows, labels)
    center = read(args.views.parent / "features.json")["voiced_hz"][1]
    data = examples(b, rows, labels, args.device)
    del rows
    args.output.mkdir(parents=True)
    # Reserve one entire clip per style for adapter selection.
    groups = [[i for i, r in enumerate(data) if r[0] == n] for n in names]
    train_ids = [i for group in groups for i in group[:-1]]
    test_ids = [group[-1] for group in groups]
    clips = [data[i] for i in train_ids]
    y_id = torch.tensor([names.index(c[0]) for c in clips], device=args.device)
    descriptors = torch.stack(
        [torch.cat([c[3].mean(0), c[3].std(0)]) for c in clips]
    ).to(args.device)
    mu = descriptors.mean(0)
    sd = descriptors.std(0).clamp_min(0.035)
    descriptors = (descriptors - mu) / sd
    x, g, y = (torch.cat([c[k] for c in clips]).to(args.device) for k in (1, 2, 3))
    owner = torch.cat([torch.full((len(c[1]),), i) for i, c in enumerate(clips)]).to(
        args.device
    )
    class_ids = [torch.where(y_id[owner] == idx)[0] for idx in range(len(names))]
    per = min(1536, min(map(len, class_ids)))
    keep = torch.cat([idx[torch.randperm(len(idx))[:per]] for idx in class_ids])
    sample_weights = torch.zeros(len(x), device=args.device)
    for idx in class_ids:
        sample_weights[idx] = 1.0 / len(idx)
    val = [
        (names.index(data[i][0]), *[w.to(args.device) for w in data[i][1:]])
        for i in test_ids
    ]
    net = StyleNet().to(args.device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0015)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.steps, eta_min=0.00005
    )
    report = dict(
        voice=args.voice,
        styles=names,
        steps=args.steps,
        frames=len(x),
        memory_per_style=per,
        training_clips=len(clips),
        validation_clips=len(val),
        curve=[],
    )
    best = math.inf

    def objective(pred, true):
        d = (pred - true).abs()
        return d[:, :16].mean() + 0.9 * d[:, 16:].mean()

    for step in range(args.steps + 1):
        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                emb = net.styles(descriptors)
                prototypes = torch.stack(
                    [
                        F.normalize(emb[y_id == j].mean(0), dim=0)
                        for j in range(len(names))
                    ]
                )
                mem = (x[keep], y[keep], owner[keep], emb)
                errors = []
                for j, vx, vg, vy in val:
                    pred = net(vx, vg, prototypes[j].expand(len(vx), -1), mem)
                    errors.append(float(objective(pred, vy)))
                score = float(np.mean(errors))
                report["curve"].append(
                    dict(
                        step=step,
                        validation=errors,
                        contrastive=float(contrastive(emb, y_id)),
                    )
                )
                print(step, errors, flush=True)
                if score < best and step:
                    report.update(best_step=step, score=score)
                    best = score
                    torch.save(
                        dict(
                            version=36,
                            center=center,
                            identity=identity(cfg),
                            names=names,
                            state=net.state_dict(),
                            prototypes=prototypes,
                            mem=mem,
                            classes=y_id[owner[keep]],
                            step=step,
                        ),
                        args.output / "styles.pt",
                    )
            if step == args.steps:
                break
        ids = torch.multinomial(sample_weights, 192, replacement=True)
        emb = net.styles(descriptors + torch.randn_like(descriptors) * 0.08)
        positive = (y_id[owner[ids], None] == y_id[None, :]) & (
            owner[ids, None] != torch.arange(len(clips), device=args.device)[None, :]
        )
        q = F.normalize(positive.float() @ emb, dim=1)
        pred = net(x[ids], g[ids], q, (x[keep], y[keep], owner[keep], emb), owner[ids])
        loss = objective(pred, y[ids]) + 0.12 * contrastive(emb, y_id)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1, error_if_nonfinite=True)
        opt.step()
        schedule.step()
    report["seconds"] = time.monotonic() - start
    (args.output / "training.json").write_text(json.dumps(report, indent=2))


class SingingStyle:
    def __init__(self, path, cfg, name, device, pitch=1.0, energy=1.0, timbre=1.0):
        if not all(0 <= v <= 1 for v in (pitch, energy, timbre)):
            raise ValueError("Style controls must be in [0,1]")
        data = torch.load(path, map_location="cpu", weights_only=True)
        if data["version"] != 36 or data["identity"] != identity(cfg):
            raise ValueError("Incompatible style bundle")
        if name not in data["names"]:
            raise ValueError("Unknown style. Choose from " + ", ".join(data["names"]))
        self.device = device
        self.pitch, self.energy, self.timbre = pitch, energy, timbre
        self.net = StyleNet()
        self.net.load_state_dict(data["state"])
        self.net.eval().to(device)
        self.mem = tuple(t.to(device) for t in data["mem"])
        idx = data["names"].index(name)
        self.proto = data["prototypes"][idx].to(device)
        self.keys = self.mem[0][data["classes"].to(device) == idx, :128] / 6
        self.center = float(data["center"])

    @torch.inference_mode()
    def retrieve(self, codes, z, voiced, amount=1.0):
        local = nsf.retrieve(
            z, voiced, F.pad(self.keys, (0, 1), value=1.0), 1.0, voiced_only=True
        )
        return torch.lerp(codes, local, 0.42 * amount * self.timbre * voiced[:, None])

    @torch.inference_mode()
    def apply(self, f, r, z):
        x, g, fast, valid, stable = describe(f, r, z)
        detail = fast.numpy()
        pred = torch.cat(
            [
                self.net(
                    a.to(self.device),
                    b.to(self.device),
                    self.proto.expand(len(a), -1),
                    self.mem,
                ).cpu()
                for a, b in zip(x.split(192), g.split(192))
            ]
        ).numpy()
        v = smooth(valid.astype(float), 2) * valid
        env = smooth(pred[:, :16], 2.6, axis=0)
        env -= env[:, 2:12].mean(1, keepdims=True)
        env = F.interpolate(
            torch.Tensor(env)[:, None], size=128, mode="linear", align_corners=False
        )[:, 0]
        env = env.clip(-0.85, 0.85) * torch.Tensor(v[:, None]) * self.timbre
        # Keep the phase of existing vibrato on sustained notes.
        depth = np.clip((pred[:, 18] + 0.03) / (detail[:, 2] + 0.03), 0.45, 1.75)
        shift = (
            0.56 * (pred[:, 16] - detail[:, 0]) * (1 - 0.65 * stable)
            + 0.62 * (depth - 1) * detail[:, 0] * stable
        )
        cents = smooth(shift * 100, 1).clip(-32, 32) * v * self.pitch
        accent = np.clip((pred[:, 19] + 0.03) / (detail[:, 3] + 0.03), 0.55, 1.6)
        gain = (
            np.log(
                np.clip(
                    1
                    + 0.65 * (pred[:, 17] - detail[:, 1])
                    + 0.45 * (accent - 1) * detail[:, 1],
                    0.78,
                    1.25,
                )
            )
            * v
            * self.energy
        )
        return (
            f * torch.Tensor(2 ** (cents / 1200)),
            r * torch.Tensor(np.exp(gain)),
            env,
            gain,
        )
