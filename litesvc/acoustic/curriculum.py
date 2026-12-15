"""Single-voice pitch curriculum with waveform feedback and gated promotion."""

import hashlib
import json
import math
import random
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio
from torch.nn import functional as F

from . import nsf, pitch
from .features import verify
from .nsf_train import package

STAGES = (1, 2, 4, 6, 9, 12)
SIZE = 128
PAIRS = 16
MIN_FRAMES = 400
PASS_PERCENT = 95


def read(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def sample(rows, size, rng, device, *, distinct=False):
    pieces = []
    for r in rng.sample(rows, size) if distinct else rng.choices(rows, k=size):
        if distinct:
            voiced = (r["f0"] > 0) & (r["rms"] > 0.015)
            start = int(voiced.unfold(0, SIZE, 1).sum(1).argmax())
        else:
            start = rng.randrange(len(r["mel"]) - SIZE + 1)
        section = slice(start, start + SIZE)
        pieces.append(
            (
                r["units"][0, section],
                r["f0"][section],
                r["rms"][section],
                r["mel"][section],
                r["control"][section],
            )
        )
    return tuple(torch.stack(col).float().to(device) for col in zip(*pieces))


def shift(f, c, steps, table):
    shifted = f * torch.exp2(steps / 12)
    ids = (shifted * 2).round().long().clamp(0, len(table) - 1)
    out = c.clone()
    out[:, :, 0] += steps * (math.log(2) / 12) * c[:, :, 1]
    out[:, :, 3:] = table[ids] * c[:, :, 1:2]
    return out


def decode(model, z, c):
    return model.decode(z, c, torch.ones_like(c[:, :, :1]))


def smooth(x):
    return F.avg_pool1d(x, 9, 1, 4, count_include_pad=False)


def errors(pred, c, reference, ctrl):
    # Subtract harmonic combs on their respective pitch grids. Never ask
    # the shifted output to reproduce the old harmonic positions.
    prior = c[:, :, 3:]
    residual = pred - 0.92 * prior - c[:, :, 2:3]
    original = reference - 0.72 * ctrl[:, :, 3:] - ctrl[:, :, 2:3]
    active = (c[:, :, 1] > 0) & (c[:, :, 2] > -5)
    stable = active.unfold(1, 3, 1).all(2) & (
        ctrl[:, :, 0].unfold(1, 3, 1).std(2) < 0.04
    )

    def average(t, m):
        return (t.mean(-1) * m).sum() / m.sum().clamp_min(1)

    colour = average((smooth(residual) - smooth(original)).abs(), active)
    jitter = average(residual.diff(n=2, dim=1).abs(), stable)
    # Relative under-excitation at harmonic peaks and excess in the gaps.
    detail = pred - smooth(pred)
    gap = average(F.relu((0.92 * prior - detail) * prior), active)
    return torch.stack([colour, jitter, gap])


@torch.no_grad()
def feedback(net, encoder, tracker, bundle, train, stage, device, out, suffix=""):
    # One batch of actual PC-NSF predictions, re-encoded without any
    # backpropagation through the frozen waveform/ASR frontends.
    net.eval()
    rng = random.Random(630 + stage)
    rows = [r for r in train if (r["f0"] > 0).float().mean() > 0.55]
    rows = list({r["digest"]: r for r in rows}.values())
    if len(rows) < PAIRS:
        raise ValueError("Need voiced training clips for pitch feedback")
    batch = sample(rows, PAIRS, rng, "cpu", distinct=True)
    u, f, r, m, c = (x.repeat_interleave(2, dim=0) for x in batch)
    signs = torch.tensor([-1, 1] * PAIRS)
    offset = signs[:, None] * stage
    hz = f * torch.exp2(offset / 12)
    controls = nsf.conditioning(hz.flatten(), r.flatten()).view(len(hz), SIZE, -1)
    pred = (
        decode(net, net.encode(u.to(device)), controls.to(device)).cpu().flatten(0, 1)
    )
    flat = hz.flatten().numpy()
    valid = np.flatnonzero(flat > 0)
    if len(valid) == 0:
        raise ValueError("No voiced frames in feedback batch")
    drive = np.exp(np.interp(np.arange(len(flat)) - 0.5, valid, np.log(flat[valid])))
    y = nsf.vocode(
        bundle / "vocoder.oudep",
        pred.clamp(-11.51, 3),
        torch.tensor(drive, dtype=torch.float32),
    )
    if not np.isfinite(y).all() or y.std() < 1e-6:
        raise ValueError("Invalid waveform in pitch feedback")
    sf.write(out / f"feedback-{stage}{suffix}.wav", y, nsf.RATE, subtype="FLOAT")
    audio = torchaudio.functional.resample(torch.from_numpy(y), nsf.RATE, 16000)
    seconds = (torch.arange(len(flat)) + 0.5) * nsf.HOP / nsf.RATE
    recovered = encoder(audio, seconds).view(len(hz), SIZE, -1)
    estimate = torch.from_numpy(tracker(audio, seconds.numpy(), 0.03)["f0"]).view_as(hz)
    cents = 1200 * (estimate.clamp_min(1) / hz.clamp_min(1)).log2().abs()
    voiced = (hz > 0) & (r > 0.015)
    voiced[:, :6] = False
    voiced[:, -6:] = False
    reliable = voiced & (estimate > 0) & (cents < 80)
    log = {}
    for sign, label in [(-1, "low"), (1, "high")]:
        keep = reliable & (signs == sign)[:, None]
        count = int((voiced & (signs == sign)[:, None]).sum())
        log[label] = dict(
            clips=PAIRS,
            frames=count,
            accepted=int(keep.sum()),
            median_cents=float(cents[keep].median()) if keep.any() else None,
        )
    return [
        a.to(device) for a in (recovered, u, c, m, reliable, controls, pred.view_as(m))
    ], log


def step(net, teacher, batch, cycle, stage, table):
    u, f, _, mel, c = batch
    amount = torch.randint(1, stage + 1, (len(f), 1), device=f.device).float()
    amount[:2] = stage
    amount *= torch.where(
        torch.arange(len(f), device=f.device)[:, None] % 2 == 0, -1.0, 1.0
    )
    if stage >= 4:
        # Continuous glides with a small vibrato, never beyond this stage.
        t = torch.linspace(0, 1, SIZE, device=f.device)
        amount = amount * (
            0.84 + 0.135 * torch.sin(6.28 * t) + 0.025 * torch.sin(31.4 * t)
        )
    moved = shift(f, c, amount, table)
    codes = net.encode(u)
    original = decode(net, codes, c)
    changed = decode(net, codes, moved)
    with torch.no_grad():
        clean = teacher.encode(u)
        anchor = decode(teacher, clean, c)
    metrics = errors(changed, moved, anchor, c)
    back, source, control, target, mask, shifted, accepted = cycle
    encoded = net.encode(back)
    reconstructed = decode(net, encoded, control)
    content = 1 - (encoded * teacher.encode(source)).sum(-1)
    reverse = (reconstructed - target).abs().mean(-1) + 0.3 * content
    # Preserve a passed register when the same content is encoded again.
    if accepted is not None:
        reverse = reverse + 0.6 * (decode(net, encoded, shifted) - accepted).abs().mean(
            -1
        )
    cycle_loss = (reverse * mask).sum() / mask.sum().clamp_min(1)
    err = original - mel
    return (
        err.abs().mean()
        + 0.25 * err.diff(dim=1).abs().mean()
        + 0.25 * metrics[0]
        + (0.05 + 0.009 * stage) * metrics[1]
        + (0.035 + 0.008 * stage) * metrics[2]
        + 0.09 * cycle_loss
        + 0.2 * (1 - (codes * clean).sum(-1)).mean()
    )


@torch.no_grad()
def evaluate(net, teacher, batch, stage, table):
    net.eval()
    u, f, _, mel, c = batch
    z = net.encode(u)
    anchor = decode(teacher, teacher.encode(u), c)
    score = {"real": float((decode(net, z, c) - mel).abs().mean())}
    for sign, label in [(-1, "low"), (1, "high")]:
        ctrl = shift(f, c, torch.full_like(f, sign * stage), table)
        score[label] = errors(decode(net, z, ctrl), ctrl, anchor, c).tolist()
    return score


def improved(before, after):
    if not after["real"] <= before["real"] * 1.04:
        return False
    for key in ("low", "high"):
        measured = after["feedback"][key]
        if (
            measured["frames"] < MIN_FRAMES
            or 100 * measured["accepted"] < PASS_PERCENT * measured["frames"]
        ):
            return False
        colour, jitter, gap = after[key]
        a, b, c = before[key]
        if not (colour <= a + 0.07 and jitter < b and gap < c):
            return False
    return True


def feedback_batch(current, bank, index):
    """Return two paired excerpts. None means consolidation, [] the first stage."""
    if bank and index % 2:
        turn, slot = divmod(index // 2, len(bank))
        group = bank[-1 - slot]
    else:
        turn = index // 2 if bank else index
        group = current
    start = 4 * (turn % (len(group[0]) // 4))
    batch = [x[start : start + 4] for x in group]
    if bank is not None and group is current:
        # The fresh prediction has not yet earned a shifted target.
        batch[-1] = None
    return batch


def clock_sample(cycle, seed):
    """Subsample each clip without modifying its acceptance mask."""
    mask = cycle[4]
    rng = torch.Generator(device=mask.device).manual_seed(seed)
    selection = torch.zeros_like(mask)
    for keep, row in zip(mask, selection):
        ids = keep.nonzero().flatten()
        order = torch.randperm(len(ids), generator=rng, device=mask.device)
        row[ids[order[: max(1, len(ids) // 2)]]] = True
    return [*cycle[:4], selection, *cycle[5:]]


def train(args):
    start = time.monotonic()
    bundle = args.model / "bundle"
    cfg = json.loads((bundle / "voice.json").read_text(encoding="utf8"))
    if cfg.get("voice") != args.voice or cfg.get("model") != "nsf-v1":
        raise ValueError("Training voice mismatch")
    if args.steps < 1 or args.batch_size < 2 or args.output.exists():
        raise ValueError("Choose positive steps, batch size >= 2 and a new output")
    torch.set_num_threads(3)
    torch.manual_seed(42)
    device = args.device
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.backends.cuda.matmul.allow_tf32 = True
    for file in ("best.pt", "bank.pt", "listen/01-original.wav"):
        verify(bundle / file, cfg["sha256"][file])
    nsf.check_vocoder(bundle / "vocoder.oudep")
    verify(bundle / "rmvpe.onnx", pitch.DIGEST)
    with (args.model / "views.pt").open("rb") as stream:
        cache = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = dict(voice=args.voice, views=cache, base=cfg["sha256"])
    checkpoint = read(args.resume) if args.resume else None
    if checkpoint and checkpoint["identity"] != identity:
        raise ValueError("Resume voice, base weights or cache mismatch")
    rows = read(args.model / "views.pt")
    train_rows = [r for r in rows if r["split"] == "train"]
    val = [r for r in rows if r["split"] == "val" and len(r["mel"]) >= SIZE]
    if (
        not val
        or not train_rows
        or {r["digest"] for r in train_rows}.intersection(
            r["digest"] for r in rows if r["split"] == "val"
        )
    ):
        raise ValueError("Need separate training and validation data")
    teacher = nsf.Singer.from_weights(bundle / "best.pt").eval().requires_grad_(False)
    for r in train_rows + val:
        r["control"] = nsf.conditioning(r["f0"], r["rms"])

    def dictionary(model):
        with torch.no_grad():
            return torch.cat(
                [
                    torch.cat(
                        [
                            model.encode(
                                r["units"][0, ::2]
                                .float()
                                .to(next(model.parameters()).device)
                            ).cpu(),
                            r["control"][::2, 1:2],
                        ],
                        1,
                    )[r["rms"][::2] > 0.002]
                    for r in train_rows
                ]
            ).half()

    if not torch.allclose(
        dictionary(teacher).float(), read(bundle / "bank.pt").float(), atol=0.002
    ):
        raise ValueError("Training cache does not match this voice dictionary")
    pool = [r for r in train_rows if len(r["mel"]) >= SIZE]
    teacher.to(device)
    net = nsf.Singer(expanded=True)
    net.load_state_dict({**net.state_dict(), **teacher.state_dict()})
    net.to(device)
    groups = [
        dict(
            params=[
                p for n, p in net.named_parameters() if n.startswith("range_") == extra
            ],
            lr=lr,
        )
        for extra, lr in [(True, 6e-5), (False, 8e-6)]
    ]
    opt = torch.optim.AdamW(groups)
    history = []
    replay = []
    if checkpoint:
        net.load_state_dict(checkpoint["model"])
        opt.load_state_dict(checkpoint["optimizer"])
        history = checkpoint["history"]
        if (
            checkpoint.get("pass_percent") != PASS_PERCENT
            or not checkpoint.get("replay_bank")
            or len(checkpoint["replay_bank"]) != len(history)
            or not all(
                improved(h["before"], h["attempts"][-1]["consolidated"])
                for h in history
            )
        ):
            raise ValueError(
                "Checkpoint lacks accepted pitch feedback. Restart from base."
            )
        replay = [[x.to(device) for x in group] for group in checkpoint["replay_bank"]]
    last = history[-1]["stage"] if history else 0
    if args.limit < last:
        raise ValueError("Pitch limit below the saved stage")
    out = args.output
    out.mkdir(parents=True)
    table = torch.cat(
        [nsf.harmonic_shape(t) for t in (torch.arange(6001) * 0.5).split(512)]
    ).to(device)
    encoder = nsf.Units(bundle / "small.pt", device)
    tracker = pitch.Pitch(bundle / "rmvpe.onnx")
    valid = sample(val, 24, random.Random(19), device)
    report = dict(
        identity=identity,
        parameters=sum(p.numel() for p in net.parameters()),
        pass_percent=PASS_PERCENT,
        clips_per_direction=PAIRS,
        clock=args.clock,
        steps=args.steps,
        batch=args.batch_size,
        history=history,
    )
    print(args.voice, report["parameters"], "parameters", flush=True)
    stages = [s for s in STAGES if last < s <= args.limit] or [last]
    for stage in stages:
        seed = 42 + stage + 100 * sum(h["stage"] == stage for h in history)
        torch.manual_seed(seed)
        rng = random.Random(seed)
        before = evaluate(net, teacher, valid, stage, table)
        cycle, initial = feedback(
            net, encoder, tracker, bundle, pool, stage, device, out
        )
        attempts = []

        def update(count, current, previous):
            # Alternate full cycles, keeping each utterance and mask together.
            net.train()
            for i in range(count):
                chosen = feedback_batch(current, previous, i)
                batch = sample(pool, args.batch_size, rng, device)
                opt.zero_grad(set_to_none=True)
                loss = step(net, teacher, batch, chosen, stage, table)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    net.parameters(), 1, error_if_nonfinite=True
                )
                opt.step()

        consolidate = max(1, args.steps // 10)
        for attempt in range(args.clock):
            sampled = None
            if attempt:
                subset = clock_sample(cycle, seed + attempt)
                sampled = dict(
                    steps=consolidate,
                    low=int(subset[4][::2].sum()),
                    high=int(subset[4][1::2].sum()),
                )
                print("clock", stage, attempt + 1, sampled, flush=True)
                update(consolidate, subset, None)
            update(args.steps, cycle, replay)
            after = evaluate(net, teacher, valid, stage, table)
            after["clock_sample"] = sampled
            cycle, quality = feedback(
                net,
                encoder,
                tracker,
                bundle,
                pool,
                stage,
                device,
                out,
                f"-after{attempt + 1}",
            )
            after["feedback"] = quality
            attempts.append(after)
            if improved(before, after):
                # Learn from the accepted prediction at this pitch before
                # changing the pitch. Check the resulting weights again.
                update(consolidate, cycle, None)
                final = evaluate(net, teacher, valid, stage, table)
                cycle, quality = feedback(
                    net,
                    encoder,
                    tracker,
                    bundle,
                    pool,
                    stage,
                    device,
                    out,
                    f"-learned{attempt + 1}",
                )
                final["feedback"] = quality
                after["consolidated"] = final
                if improved(before, final):
                    break
        else:
            report["blocked"] = dict(
                stage=stage,
                before=before,
                attempts=attempts,
                initial_feedback=initial,
                feedback=quality,
            )
            print("held at", last, report["blocked"], flush=True)
            break
        history.append(
            dict(
                stage=stage,
                before=before,
                attempts=attempts,
                initial_feedback=initial,
                feedback=quality,
                steps=args.steps,
                consolidate_steps=consolidate,
                replay_stage=last or None,
                replay_updates_per_attempt=args.steps // 2 if replay else 0,
                replay_stages=[h["stage"] for h in history],
                batch=args.batch_size,
            )
        )
        replay.append(cycle)
        torch.save(
            dict(
                identity=identity,
                model=net.state_dict(),
                optimizer=opt.state_dict(),
                replay_bank=[[x.detach().cpu() for x in group] for group in replay],
                pass_percent=PASS_PERCENT,
                history=history,
            ),
            out / f"stage-{stage}.pt",
        )
        last = stage
        print(
            "passed",
            stage,
            "learned",
            consolidate,
            "replay",
            history[-1]["replay_stage"],
            quality,
            round(time.monotonic() - start, 1),
            flush=True,
        )
    report.update(
        last=last,
        seconds=time.monotonic() - start,
        peak_cuda_bytes=torch.cuda.max_memory_allocated() if device == "cuda" else 0,
    )
    (out / "training.json").write_text(json.dumps(report, indent=2))
    if not history:
        raise ValueError("No new stage passed, see training.json")
    saved = out / f"stage-{last}.pt"
    net.load_state_dict(read(saved if saved.exists() else args.resume)["model"])
    net.eval()
    torch.save(net.state_dict(), out / "best.pt")
    torch.save(dictionary(net), out / "bank.pt")
    package(
        out,
        bundle,
        bundle / "vocoder.oudep",
        bundle / "listen/01-original.wav",
        args.voice,
    )
