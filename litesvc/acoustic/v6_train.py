"""Train a V6 character from independently partitioned speech or singing."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from scipy.signal import resample_poly
import torch
from torch.nn import functional as F

from . import v6_loss as loss
from .v6_decode import aligned, carrier, decode
from .spectral_loss import SpectralLoss
from .v6 import Singer, Reader, PhoneCritic, prosody
from .v6_lyrics import tokens, align


def dataset(folder, device):
    rows = [
        torch.load(p, map_location="cpu", weights_only=True)
        for p in sorted(folder.glob("*.pt"))
    ]
    if {r["split"] for r in rows} != {"train", "val"} or len(
        {r["name"] for r in rows}
    ) != len(rows):
        raise ValueError("V6 requires distinct train and val recordings")
    train = [r["c"] for r in rows if r["split"] == "train"]
    if len(train) < 2:
        raise ValueError("V6 needs at least two training samples")
    bank = torch.cat(train).float().to(device)
    data = {"train": [], "val": []}
    seen = set()
    offset = human = 0
    for row in rows:
        key = hashlib.sha256(row["audio"].numpy().tobytes()).digest()
        if key in seen:
            raise ValueError("Duplicate V6 audio: " + row["name"])
        seen.add(key)
        f = row["f"]
        dyn = prosody(f, row["confidence"], row["audio"])
        ids = tokens(row["text"], row["phones"])
        guide = row.get("guide")
        human += bool(ids) or guide is not None
        if guide is None:
            guide = align(row["logits"].numpy(), len(f), ids)
        skip = None
        if row["split"] == "train":
            skip = slice(offset, offset + len(row["c"]))
            offset = skip.stop
        c, ref = aligned(row["c"].float().to(device), f, bank, skip)
        wave = torch.from_numpy(resample_poly(row["audio"].numpy(), 400, 441))
        data[row["split"]].append(
            (c.half().cpu(), row["w"], ref.half().cpu(), f, dyn, guide, wave)
        )
    print(
        "train",
        len(train),
        "val",
        len(data["val"]),
        "transcribed",
        human,
        "pseudo",
        len(rows) - human,
        flush=True,
    )
    return data, bank.half().cpu()


def batch(rows, indices, device, length=128, random=True):
    clips = []
    for i in indices:
        row = rows[i]
        n = len(row[3])
        if n < length:
            raise ValueError("Recording too short for crop")
        start = int(torch.randint(n - length + 1, ())) if random else (n - length) // 2
        end = start + length
        clips.append(
            [x[start:end] for x in row[:-1]] + [row[-1][start * 400 : end * 400]]
        )
    return [torch.stack(v).float().to(device) for v in zip(*clips)]


def sample(rows, size, device, long=True):
    length = (
        (64, 64, 64, 128, 128, 128, 256, 256, 256, 512)[int(torch.randint(10, ()))]
        if long
        else 64
    )
    while True:
        eligible = [i for i, r in enumerate(rows) if len(r[3]) >= length]
        if eligible:
            break
        length //= 2
    idx = [eligible[i] for i in torch.randint(len(eligible), (size,))]
    return batch(rows, idx, device, length)


def fit(
    folder,
    bundle,
    output,
    device,
    steps=320,
    *,
    voice=None,
    warm=400,
    batch_size=2,
    interval=80,
    fusion_lr=0.00035,
    role_lr=0.00012,
    edge_weight=0.2,
    delta_weight=0.8,
    seed=51,
    phone_weight=0.3,
    ctc_weight=0.04,
    adv_weight=0.015,
    pitch_weight=0.2,
    energy_weight=0.25,
    init=None,
):
    if (
        min(steps, interval, batch_size) < 1
        or warm < 0
        or not all(
            0 <= v <= 5
            for v in (ctc_weight, adv_weight, pitch_weight, energy_weight, phone_weight)
        )
        or not all(0.00002 <= v <= 0.01 for v in (fusion_lr, role_lr))
    ):
        raise ValueError("Invalid training schedule")
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    start = time.monotonic()
    data, bank = dataset(folder, device)
    meta = json.loads((bundle / "voice.json").read_text(encoding="utf8"))
    net = Singer().to(device)
    decoder = carrier(bundle, device)
    role = {k: p for k, p in decoder.named_parameters() if p.requires_grad}
    if init is not None:
        initial = torch.load(init, map_location="cpu", weights_only=True)
        if (
            initial["version"] != 6
            or initial["base"] != meta["sha256"]["best.pt"]
            or initial["voice"] != (voice or meta["voice"])
            or set(initial["role"]) != set(role)
            or not torch.equal(initial["bank"], bank)
        ):
            raise ValueError(
                "V6 fine-tuning needs the same role, ordered training features and split"
            )
        net.load_state_dict(initial["weights"], strict=True)
        with torch.no_grad():
            for key, parameter in role.items():
                parameter.copy_(initial["role"][key])
        del initial
    annotated = [r for r in data["train"] if r[5][:, 1].max() > 0.3]
    spectral = SpectralLoss(device)
    reader = Reader().to(device)
    critic = PhoneCritic().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    teacher_opt = torch.optim.AdamW(reader.parameters(), lr=0.002)
    discriminator = torch.optim.AdamW(critic.parameters(), lr=0.0002)

    def forward(b, training):
        c, w, ref, f, dyn, guide, y = b
        units, edge, aux, phone, pred = net(
            c, w, ref, f, dyn, guide if training else None
        )
        ce = loss.classification(phone, guide)
        boundary = F.binary_cross_entropy_with_logits(edge, guide[:, :, 2])
        mel = spectral.logmel(y)
        aux_loss = F.l1_loss(aux, mel) + 0.25 * F.smooth_l1_loss(
            pred, dyn[:, :, [0, 1, 5]]
        )
        return units, mel, ce, boundary, aux_loss

    # Fit only on real train audio. Keep the reader independent of the generator.
    for i in range(max(warm, 200 if ctc_weight else 0)):
        b = sample(data["train"], 8, device, long=False)
        if i < warm and init is None:
            _, mel, ce, edge, aux = forward(b, True)
            opt.zero_grad(set_to_none=True)
            (aux + edge + phone_weight * ce).backward()
            opt.step()
        else:
            mel = spectral.logmel(b[-1])
        if ctc_weight:
            logits = reader(mel)
            read_loss = loss.sequence(logits, b[-2]) + 0.25 * loss.classification(
                logits, b[-2]
            )
            if read_loss.requires_grad:
                teacher_opt.zero_grad(set_to_none=True)
                read_loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    reader.parameters(), 5, error_if_nonfinite=True
                )
                teacher_opt.step()
        if (i + 1) % 100 == 0:
            print(
                "warm",
                i + 1,
                "reader",
                float(read_loss) if ctc_weight else "off",
                flush=True,
            )
    # cuDNN needs train-mode RNN workspaces for gradients to the input.
    # Reader has no dropout or batch statistics. Its parameters stay frozen.
    reader.train().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(params=net.parameters(), lr=fusion_lr),
            dict(params=list(role.values()), lr=role_lr),
        ],
        weight_decay=0.001,
    )
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00002)

    def evaluate(b, training):
        units, real, ce, edge, aux = forward(b, training)
        f, dyn, guide, target = b[3:]
        wave = decode(decoder, units, f)
        metrics = spectral.waveform(wave, target)
        pitch, energy = loss.dynamics_loss(wave, target, f, dyn)
        fake = spectral.logmel(wave)
        ctc = loss.sequence(reader(fake), guide) if ctc_weight else ce.new_zeros(())
        total = (
            metrics[0]
            + delta_weight * metrics[1]
            + 0.55 * metrics[2]
            + edge_weight * edge
            + 0.12 * aux
            + phone_weight * ce
            + pitch_weight * pitch
            + energy_weight * energy
            + ctc_weight * ctc
        )
        # Keep adversarial scores out of checkpoint selection: the judge changes.
        if training and adv_weight:
            critic.requires_grad_(True)
            d = loss.adversary(critic, real, fake, guide)
            discriminator.zero_grad(set_to_none=True)
            d.backward()
            torch.nn.utils.clip_grad_norm_(
                critic.parameters(), 5, error_if_nonfinite=True
            )
            discriminator.step()
            critic.requires_grad_(False)
            adversarial = -loss.mean_weighted(
                critic(fake, guide[:, :, 0].long()), guide[:, :, 1]
            )
            total = total + adv_weight * adversarial
        return torch.stack([total, *metrics, edge, aux, ce, pitch, energy, ctc])

    @torch.no_grad()
    def validate():
        net.eval()
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            torch.manual_seed(52)
            values = []
            for i, row in enumerate(data["val"]):
                duration = min(256, len(row[3]))
                values.append(
                    evaluate(batch(data["val"], [i], device, duration, False), False)
                )
            result = torch.stack(values).mean(0).tolist()
        net.train()
        return result

    best = float("inf")
    curve = []
    for step in range(steps + 1):
        if step % interval == 0 or step == steps:
            metrics = validate()
            curve.append([step, *metrics])
            print("val", curve[-1], "elapsed", time.monotonic() - start, flush=True)
            if step and metrics[0] < best:
                best = metrics[0]
                state = dict(
                    version=6,
                    voice=voice or meta["voice"],
                    base=meta["sha256"]["best.pt"],
                    step=step,
                    weights=net.state_dict(),
                    role=role,
                    bank=bank,
                )
                tmp = output.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(output)
            output.with_suffix(".json").write_text(json.dumps(curve, indent=2))
        if step == steps:
            break
        # Alternate supervised crops with the full population to retain coverage.
        pool = annotated if annotated and step % 2 == 0 else data["train"]
        b = sample(pool, batch_size, device)
        opt.zero_grad(set_to_none=True)
        values = evaluate(b, True)
        values[0].backward()
        torch.nn.utils.clip_grad_norm_(
            [*net.parameters(), *role.values()], 5, error_if_nonfinite=True
        )
        opt.step()
        schedule.step()
        if (step + 1) % 20 == 0:
            print(
                "step", step + 1, float(values[0]), time.monotonic() - start, flush=True
            )
    if best == float("inf"):
        raise ValueError("No finite V6 checkpoint")
    if device == "cuda":
        print("peak", torch.cuda.max_memory_allocated(), flush=True)


def train_character(args):
    from .v6_data import prepare

    device = "cuda" if torch.cuda.is_available() else "cpu"
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as tmp:
        prepare(args.manifest, args.source, args.models, Path(tmp), device)
        fit(
            Path(tmp),
            args.bundle,
            args.output / "v6.pt",
            device,
            args.steps,
            warm=args.warm,
            init=args.init,
            batch_size=args.batch_size,
            interval=args.interval,
            fusion_lr=args.fusion_lr,
            role_lr=args.role_lr,
            phone_weight=args.phone_weight,
            pitch_weight=args.pitch_weight,
            energy_weight=args.energy_weight,
            ctc_weight=args.ctc_weight,
            adv_weight=args.adv_weight,
        )
