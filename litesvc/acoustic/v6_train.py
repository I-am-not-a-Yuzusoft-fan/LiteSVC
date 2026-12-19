"""Train a V6 character from independently partitioned speech or singing."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from scipy.signal import resample_poly
import torch
from torch.nn import functional as F

from . import v6_loss as loss, v6_content, v6_tone, v64_phone, v65_generator
from .v6_harmonic import HarmonicCritic
from .v6_decode import carrier, decode
from .spectral_loss import SpectralLoss
from .v6 import Singer, Reader, PhoneCritic, prosody
from .v6_lyrics import tokens, align


def dataset(folder, device, *, v64=False):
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
    bank = v6_content.dictionary(train).to(device)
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
        if v64:
            guide = v64_phone.condition(guide, row.get("logits"))
        skip = None
        if row["split"] == "train":
            skip = slice(offset, offset + len(row["c"]))
            offset = skip.stop
        c, ref, clean = v6_content.align(row["c"].float().to(device), f, bank, skip)
        wave = torch.from_numpy(resample_poly(row["audio"].numpy(), 400, 441))
        data[row["split"]].append(
            (
                c.half().cpu(),
                row["w"],
                ref.half().cpu(),
                f,
                dyn,
                clean.half().cpu(),
                guide,
                wave,
            )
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


def batch(rows, indices, device, length=128, random=True, *, onset=False):
    clips = []
    for i in indices:
        row = rows[i]
        n = len(row[3])
        if n < length:
            raise ValueError("Recording too short for crop")
        start = int(torch.randint(n - length + 1, ())) if random else (n - length) // 2
        if onset and random:
            centres = torch.where(
                v65_generator.consonants(row[6][:, 3]) & (row[6][:, 1] > 0.12)
            )[0]
            if len(centres):
                t = int(centres[torch.randint(len(centres), ())])
                start = min(
                    n - length,
                    max(0, t - int(torch.randint(length // 4, 3 * length // 4, ()))),
                )
        end = start + length
        clips.append(
            [x[start:end] for x in row[:-1]] + [row[-1][start * 400 : end * 400]]
        )
    return [torch.stack(v).float().to(device) for v in zip(*clips)]


def sample(rows, size, device, long=True, max_frames=512, *, onset=False):
    length = (
        (64, 64, 64, 128, 128, 128, 256, 256, 256, 512)[int(torch.randint(10, ()))]
        if long
        else 64
    )
    length = min(length, max_frames)
    while True:
        eligible = [i for i, r in enumerate(rows) if len(r[3]) >= length]
        if eligible:
            break
        length //= 2
    idx = [eligible[i] for i in torch.randint(len(eligible), (size,))]
    return batch(rows, idx, device, length, onset=onset)


def clarity_loss(fake, real):
    # Mel bins above about 4.5 kHz at 40 kHz. Track temporal placement, not total brightness.
    def contrast(x):
        return x[..., 51:66].mean(-1) - x[..., 12:40].mean(-1)

    a, b = contrast(fake), contrast(real)
    transient = F.smooth_l1_loss(a, b) + F.l1_loss(a.diff(dim=1), b.diff(dim=1))
    # Long-term spectral envelope of the actual character crop.
    envelope = F.l1_loss(fake.mean(1), real.mean(1))
    return transient, envelope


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
    accumulate=2,
    interval=80,
    fusion_lr=0.00035,
    role_lr=0.00012,
    edge_weight=0.2,
    delta_weight=0.8,
    seed=51,
    phone_weight=0.3,
    ctc_weight=0.04,
    adv_weight=0.015,
    harmonic_weight=0.03,
    pitch_weight=0.2,
    energy_weight=0.25,
    init=None,
    phrase=False,
    v64=False,
    v65=False,
):
    v64 = v64 or v65
    phrase = phrase or v64
    if (
        min(steps, interval, batch_size, accumulate) < 1
        or warm < 0
        or not all(
            0 <= v <= 5
            for v in (
                ctc_weight,
                adv_weight,
                harmonic_weight,
                pitch_weight,
                energy_weight,
                phone_weight,
            )
        )
        or not all(0.00002 <= v <= 0.01 for v in (fusion_lr, role_lr))
    ):
        raise ValueError("Invalid training schedule")
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    start = time.monotonic()
    data, bank = dataset(folder, device, v64=v64)
    from .v6_hum import prototype

    hum_anchor = prototype(data["train"])
    from .v6_decode import base_info

    # Free temporary dictionary search buffers before loading the waveform model.
    if device == "cuda":
        torch.cuda.empty_cache()
    base, default_voice = base_info(bundle)
    if default_voice is not None or not voice:
        raise ValueError("New V6 training requires tools/v6 and an explicit role name")
    net = Singer(role_content=True).to(device)
    net.role_units.calibrate(bank)
    net.protect_onsets = True
    decoder = carrier(bundle, device)
    role = {k: p for k, p in decoder.named_parameters() if p.requires_grad}
    if init is not None:
        initial = torch.load(init, map_location="cpu", weights_only=True)
        if (
            initial["version"] != 6
            or initial.get("content") != v6_content.FORMAT
            or initial["base"] != base
            or initial["voice"] != (voice)
            or set(initial["role"]) != set(role)
            or not torch.equal(initial["bank"], bank)
        ):
            raise ValueError(
                "V6 fine-tuning needs the same role, ordered training features and split"
            )
        if initial.get("articulation") is not None:
            if not v64 or initial["articulation"] != v64_phone.FORMAT:
                raise ValueError("V6.4 checkpoint requires V6.4 training")
            net.articulation = v64_phone.PhoneAdapter().to(device)
        if initial.get("generator") is not None:
            if not v65 or initial["generator"] != v65_generator.FORMAT:
                raise ValueError("V6.5 generator requires V6.5 training")
            net.onsets = v65_generator.ConsonantGenerator().to(device)
        net.load_state_dict(initial["weights"], strict=True)
        with torch.no_grad():
            for key, parameter in role.items():
                parameter.copy_(initial["role"][key])
        del initial
    if v64:
        if not hasattr(net, "articulation"):
            net.articulation = v64_phone.PhoneAdapter().to(device)
        net.articulation.calibrate(data["train"], net.role_units)
        if init is not None:
            net.requires_grad_(False)
            net.articulation.requires_grad_(True)
        print(
            "V6.4 角色音素原型数",
            int(net.articulation.centroids.any(1).sum()),
            flush=True,
        )
    if v65:
        if init is not None:
            net.requires_grad_(False)
        if not hasattr(net, "onsets"):
            net.onsets = v65_generator.ConsonantGenerator().to(device)
        net.onsets.requires_grad_(True)
        local_reader = v65_generator.LocalReader().to(device)
        local_opt = torch.optim.AdamW(local_reader.parameters(), lr=0.0015)
        print(
            "V6.5 RVC 内部辅音重建，训练集事件",
            sum(
                int(v65_generator.consonants(row[6][:, 3]).sum())
                for row in data["train"]
            ),
            flush=True,
        )
    annotated = [r for r in data["train"] if r[6][:, 1].max() > 0.3]
    spectral = SpectralLoss(device)
    reader = Reader().to(device)
    critic = PhoneCritic().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.001)
    teacher_opt = torch.optim.AdamW(reader.parameters(), lr=0.002)
    discriminator = torch.optim.AdamW(critic.parameters(), lr=0.0002)

    if harmonic_weight:
        harmonic = HarmonicCritic().to(device)
        harmonic_opt = torch.optim.AdamW(harmonic.parameters(), lr=0.0002)

    def restore(units, f, clean, guide, *, warmup=False, training=True):
        with torch.no_grad():
            teacher = v65_generator.prior(decoder, clean, f)[0]
        if training:
            # Erase a fraction of short contrasts to teach recovery from neighbouring phones.
            blur = F.avg_pool1d(
                units.transpose(1, 2), 15, 1, 7, count_include_pad=False
            ).transpose(1, 2)
            mask = v65_generator.envelope(guide).transpose(1, 2)
            drop = torch.rand(len(f), 1, 1, device=f.device) < (0.6 if warmup else 0.25)
            units = torch.lerp(units, blur, drop * mask * 0.8)
        if warmup:
            prior = v65_generator.prior(decoder, units, f)[0]
            loc = net.onsets(prior, guide)[0]
            wave = None
        else:
            wave, loc = net.onsets.render(decoder, units, f, guide)
        return wave, v65_generator.recovery(loc, teacher, guide)

    def forward(b, training):
        c, w, ref, f, dyn, clean, guide, y = b
        units, edge, aux, phone, pred, content, context = net(
            c, w, ref, f, dyn, guide if training or v64 else None, return_context=True
        )
        ce = loss.classification(phone, guide)
        boundary = F.binary_cross_entropy_with_logits(edge, guide[:, :, 2])
        mel = spectral.logmel(y)
        aux_loss = F.l1_loss(aux, mel) + 0.25 * F.smooth_l1_loss(
            pred, dyn[:, :, [0, 1, 5]]
        )
        unit_loss = net.role_units.supervision(content, clean)
        if v64:
            unit_loss = unit_loss + 0.45 * net.role_units.supervision(units, clean)
            unit_loss = unit_loss + 0.5 * net.articulation.supervision(
                context, units, clean, net.role_units, guide
            )
        return (
            units,
            mel,
            ce,
            boundary,
            aux_loss,
            unit_loss,
        )

    # Fit only on real train audio. Keep the reader independent of the generator.
    for i in range(max(warm, 200 if ctc_weight else 0)):
        b = sample(data["train"], 8, device, long=False, onset=v65)
        if i < warm and (init is None or v64):
            units, mel, ce, edge, aux, unit_loss = forward(b, True)
            if v65:
                unit_loss = unit_loss + restore(units, b[3], b[5], b[6], warmup=True)[1]
            opt.zero_grad(set_to_none=True)
            (aux + edge + phone_weight * ce + unit_loss).backward()
            opt.step()
        else:
            mel = spectral.logmel(b[-1])
        if v65 and ctc_weight:
            local_opt.zero_grad(set_to_none=True)
            local_loss = local_reader.fit_loss(mel, b[6])
            local_loss.backward()
            torch.nn.utils.clip_grad_norm_(
                local_reader.parameters(), 5, error_if_nonfinite=True
            )
            local_opt.step()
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
    if v64:
        net.requires_grad_(True)
    if v65:
        local_reader.eval().requires_grad_(False)
    opt = torch.optim.AdamW(
        [
            dict(
                params=[
                    v for k, v in net.named_parameters() if not k.startswith("onsets.")
                ],
                lr=fusion_lr * (0.35 if v65 and init is not None else 1.0),
            ),
            *([dict(params=net.onsets.parameters(), lr=fusion_lr * 2)] if v65 else []),
            dict(
                params=[v for k, v in role.items() if k.startswith("model.emb_g.")],
                lr=role_lr * 5,
            ),
            dict(
                params=[v for k, v in role.items() if not k.startswith("model.emb_g.")],
                lr=role_lr * 0.05,
            ),
        ],
        weight_decay=0.001,
    )
    if device == "cuda":
        torch.cuda.empty_cache()
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.000001)

    for parameter in role.values():
        parameter.requires_grad_(False)
    unfreeze = max(0, steps // 3)

    def evaluate(b, training):
        units, real, ce, edge, aux, unit_loss = forward(b, training)
        f, dyn, clean, guide, target = b[3:]
        if v65:
            wave, recovery = restore(units, f, clean, guide, training=training)
        else:
            wave = decode(decoder, units, f)
        metrics = spectral.waveform(wave, target)
        pitch, energy = loss.dynamics_loss(wave, target, f, dyn)
        fake = spectral.logmel(wave)
        ctc = ce.new_zeros(())
        rival = None
        if ctc_weight:
            heard = reader(fake)
            ctc = loss.sequence(heard, guide)
            if phrase:
                with torch.no_grad():
                    expected = reader(real)
                ctc = ctc + loss.phone_edges(heard, expected, guide)
                if v64:
                    rival = v64_phone.competitor(heard, guide)
                    ctc = ctc + v64_phone.margin(heard, expected, guide)
        transient, identity = clarity_loss(fake, real)
        total = (
            0.55 * transient
            + 0.25 * identity
            + metrics[0]
            + delta_weight * metrics[1]
            + 0.55 * metrics[2]
            + edge_weight * edge
            + 0.12 * aux
            + 0.45 * unit_loss
            + phone_weight * ce
            + pitch_weight * pitch
            + energy_weight * energy
            + ctc_weight * ctc
        )
        extras = []
        if v65:
            onset = v65_generator.transient(wave, target, guide, spectral.windows[512])
            readback = (
                local_reader.readback(fake, real, guide)
                if ctc_weight
                else ce.new_zeros(())
            )
            total = total + 0.65 * recovery + 0.72 * onset + 2 * ctc_weight * readback
            extras = [recovery, onset, readback]
        # Keep adversarial scores out of checkpoint selection: the judge changes.
        if training and adv_weight:
            critic.requires_grad_(True)
            d = loss.adversary(critic, real, fake, guide, rival=rival)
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
        if training and harmonic_weight:
            harmonic_loss = harmonic.update(harmonic_opt, target, wave, f, dyn[..., 4])
            total = total + harmonic_weight * harmonic_loss
        return torch.stack(
            [
                total,
                *metrics,
                edge,
                aux,
                ce,
                pitch,
                energy,
                ctc,
                transient,
                identity,
                unit_loss,
                *extras,
            ]
        )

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
        if step == unfreeze:
            print("V6 低学习率解冻波形解码器", step, flush=True)
            for key, parameter in role.items():
                if not (v65 and init is not None and key.startswith("model.emb_g.")):
                    parameter.requires_grad_(True)
        if step % interval == 0 or step == steps:
            metrics = validate()
            curve.append([step, *metrics])
            print("val", curve[-1], "elapsed", time.monotonic() - start, flush=True)
            if step and metrics[0] < best:
                best = metrics[0]
                state = dict(
                    version=6,
                    protect_onsets=True,
                    content=v6_content.FORMAT,
                    harmonic_weight=harmonic_weight,
                    voice=voice,
                    base=base,
                    step=step,
                    weights=net.state_dict(),
                    role=role,
                    bank=bank,
                    hum_anchor=hum_anchor,
                )
                if v64:
                    state["articulation"] = v64_phone.FORMAT
                if v65:
                    state["generator"] = v65_generator.FORMAT
                tmp = output.with_suffix(".tmp")
                torch.save(state, tmp)
                tmp.replace(output)
            output.with_suffix(".json").write_text(json.dumps(curve, indent=2))
        if step == steps:
            break
        # Alternate supervised crops with the full population to retain coverage.
        pool = annotated if annotated and step % 2 == 0 else data["train"]
        opt.zero_grad(set_to_none=True)
        for micro in range(accumulate):
            b = sample(
                pool,
                batch_size,
                device,
                max_frames=max(64, 512 // batch_size),
                onset=v65 and (step + micro) % 2 == 0,
            )
            values = evaluate(b, True)
            (values[0] / accumulate).backward()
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
    from . import v6_rvc
    import shutil

    device = "cuda" if torch.cuda.is_available() else "cpu"
    v65 = getattr(args, "v65", False)
    v64 = getattr(args, "v64", False) or v65
    diction36 = getattr(args, "diction36", False)
    if diction36 and not v65:
        raise ValueError("--diction36 requires --v65")
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as tmp:
        prepare(
            args.manifest,
            args.source,
            args.models,
            Path(tmp),
            device,
            filter_harmony=args.kind != "speech",
            v62=args.v62 or getattr(args, "v63", False) or v64,
            v64=v64,
        )
        if args.init:
            for filename in ("base.json", "generator.ts"):
                shutil.copyfile(args.bundle / filename, args.output / filename)
        else:
            v6_rvc.fit(
                Path(tmp),
                args.bundle,
                args.output,
                device,
                args.rvc_steps,
                batch_size=args.batch_size,
            )
        spectrum = v6_tone.calibration(Path(tmp))
        fit(
            Path(tmp),
            args.output,
            args.output / "v6.pt",
            device,
            args.steps,
            voice=args.voice,
            warm=args.warm,
            init=args.init,
            batch_size=args.batch_size,
            accumulate=args.accumulate,
            interval=args.interval,
            fusion_lr=args.fusion_lr,
            role_lr=args.role_lr,
            phone_weight=args.phone_weight,
            pitch_weight=args.pitch_weight,
            energy_weight=args.energy_weight,
            ctc_weight=args.ctc_weight,
            adv_weight=args.adv_weight,
            harmonic_weight=args.harmonic_weight,
            phrase=getattr(args, "v63", False) or v64,
            v64=v64,
            v65=v65,
        )

        if diction36:
            from . import v65_diction

            v65_diction.fit(Path(tmp), args.models, args.output, device)
    settings = {
        key: getattr(args, key)
        for key in (
            "warm",
            "batch_size",
            "accumulate",
            "interval",
            "fusion_lr",
            "role_lr",
            "phone_weight",
            "pitch_weight",
            "energy_weight",
            "ctc_weight",
            "adv_weight",
            "harmonic_weight",
        )
    }
    if args.v62 or getattr(args, "v63", False):
        settings["frontend"] = "v6.2"
        settings["phrase_readback"] = getattr(args, "v63", False)
    if v64:
        settings.update(
            frontend="v6.4", articulation=v64_phone.FORMAT, phrase_readback=True
        )
    if v65:
        settings.update(frontend="v6.5", generator=v65_generator.FORMAT)
    settings["joint"] = args.steps
    settings["rvc_steps"] = args.rvc_steps if not args.init else 0
    settings["content"] = v6_content.FORMAT
    write_profile(
        args.output, args.voice, args.manifest, settings, args.kind, spectrum=spectrum
    )


def write_profile(folder, voice, manifest, settings, kind, *, spectrum=None):
    def digest(path):
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    info = dict(
        voice=voice,
        format="independent-v1",
        settings=settings,
        kind=kind,
        samples=len(json.loads(manifest.read_text(encoding="utf8"))),
        manifest_sha256=digest(manifest),
        checkpoint_sha256=digest(folder / "v6.pt"),
    )
    if spectrum is not None:
        info["spectrum"] = spectrum
    temp = folder / "v6-role.tmp"
    temp.write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf8")
    temp.replace(folder / "v6-role.json")
