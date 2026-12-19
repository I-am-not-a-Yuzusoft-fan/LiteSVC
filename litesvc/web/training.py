"""Train an independent voice from a local audio directory."""

from pathlib import Path
from types import SimpleNamespace
import hashlib
import shutil
import random
import numpy as np
import soundfile as sf
import torch
import torchaudio
from ..acoustic import curriculum, diffusion, nsf, nsf_train, pitch, styles
from .library import V6_VERSIONS, LEAD_VERSIONS, ROOT, files, save, publish
from .stems import RATE, load_audio, separator, cached_isolate, lead

MODELS = ROOT / "tools/checkpoints"


def candidates(cfg, run, device):
    folder = Path(cfg["folder"])
    paths = files(folder)
    if not paths:
        raise ValueError("样本文件夹没有支持的音频")
    transcripts = None
    if cfg.get("sidecars"):
        from .transcripts import Transcripts

        generate = cfg.get("auto_lyrics", False)
        if generate and len({p.with_suffix("") for p in paths}) != len(paths):
            raise ValueError(
                "同一目录存在同名的不同格式音频，请先区分文件名再自动生成歌词"
            )
        transcripts = Transcripts(
            MODELS,
            device,
            generate,
            clean_dir=run / "cleaned" if cfg.get("clean_lrc", True) else None,
            root=folder,
            sync_lyrics=cfg.get("sync_lyrics", True),
        )
    random.Random(36).shuffle(paths)
    groups = cfg["group"]
    seen = set()
    clips = []
    tracker = pitch.Pitch(MODELS / "rmvpe.onnx")
    for i, p in enumerate(paths):
        if len(clips) >= cfg["limit"]:
            break
        label = ""
        if groups == "file":
            label = p.stem
        if groups == "folder":
            if p.parent == folder:
                raise ValueError("按子目录分组时，请将所有样本放到声线子目录内")
            label = p.relative_to(folder).parts[0]
        print("整理样本", i + 1, "/", len(paths), p.name, flush=True)
        if sf.info(p).duration < 1.8:
            continue
        x = load_audio(p)
        if cfg["kind"] == "song":
            x = cached_isolate(x, device)
            if cfg.get("train_solo"):
                from .stems import solo

                x = solo(x, device)
        full = cfg.get("version") in LEAD_VERSIONS and cfg["kind"] != "speech"
        song_guide = (
            transcripts.guide(p, x.mean(1) if full else lead(x))
            if transcripts
            else None
        )
        count = 0
        for a in range(0, len(x), 7 * RATE):
            if len(clips) >= cfg["limit"] or count >= max(
                4, (cfg["limit"] + len(paths) - 1) // len(paths)
            ):
                break
            chunk = x[a : a + 7 * RATE]
            if len(chunk) < 1.8 * RATE:
                continue
            y = chunk.mean(1) if full else lead(chunk)
            if y.std() < 0.004:
                continue
            y *= min(0.12 / y.std(), 0.89 / np.max(np.abs(y)))
            y[:441] *= np.linspace(0, 1, 441)
            y[-441:] *= np.linspace(1, 0, 441)
            digest = hashlib.sha256(y.tobytes()).hexdigest()
            if digest in seen:
                continue
            t, _, r = nsf.grid(y, RATE)
            audio = torchaudio.functional.resample(torch.from_numpy(y), RATE, 16000)
            f = tracker(audio, t.numpy(), 0.03)["f0"]
            voiced = (f > 65) & (r.numpy() > 0.012)
            if (
                voiced.mean() < (0.18 if cfg["kind"] in ("speech", "mixed") else 0.36)
                or voiced[::2].sum() < 32
            ):
                continue
            clips.append(
                dict(
                    digest=digest,
                    label=label,
                    source=str(p.relative_to(folder)),
                    second=a // RATE,
                    y=y,
                    f=f,
                )
            )
            if song_guide is not None:
                start = a // 441
                guide = song_guide[start : start + len(y) // 441]
                if guide[:, 1].any():
                    clips[-1]["guide"] = guide.clone()
            count += 1
            seen.add(digest)
    separator.cache_clear()
    if cfg.get("train_solo"):
        from .stems import karaoke_model

        karaoke_model.cache_clear()
    return clips


def partition(clips):
    if len(clips) < 4:
        raise ValueError("至少需要 4 段不同的有效样本，每段 1.8 秒以上，请补充素材")
    labels = {}
    groups = sorted({c["label"] for c in clips})
    if groups != [""] and len(groups) < 2:
        raise ValueError("声线分组至少需要两组，单一声线请关闭分组")
    for name in groups:
        rows = [c for c in clips if c["label"] == name]
        if len(rows) < 4:
            raise ValueError(f"声线 {name} 不足 4 个有效片段，请增加样本或提高片段上限")
        # Prefer holding out a whole recording when enough clips remain.
        n = max(1, len(rows) // 8)
        sources = {r["source"] for r in rows[-n:]}
        whole = [r for r in rows if r["source"] in sources]
        held = {
            r["digest"] for r in (whole if len(rows) - len(whole) >= 3 else rows[-n:])
        }
        for row in rows:
            row["split"] = "val" if row["digest"] in held else "train"
            if name and row["split"] == "train":
                labels[row["digest"]] = name
    return labels


def prepare(cfg, run, device):
    base = run / "base"
    base.mkdir()
    clips = candidates(cfg, run, device)
    labels = partition(clips)
    save(
        run / "samples.json",
        [{k: v for k, v in r.items() if k not in ("y", "f")} for r in clips],
    )
    save(run / "labels.json", labels)
    print("提取内容与音高特征", len(clips), "段", flush=True)
    encoder = nsf.Units(MODELS / "small.pt", device)
    bank = []
    filters = nsf.mel_filters()
    for row in clips:
        y = row["y"]
        sec, fr, rms = nsf.grid(y, RATE)
        mel = (
            (torch.fft.rfft(fr * torch.hann_window(2048)).abs() @ filters)
            .clamp_min(1e-5)
            .log()
        )
        audio = torchaudio.functional.resample(torch.from_numpy(y), RATE, 16000)
        rates = nsf_train.RATES if row["split"] == "train" else nsf_train.RATES[:1]
        units = torch.stack([encoder(audio, sec, rate).half() for rate in rates])
        bank.append(
            dict(
                split=row["split"],
                digest=row["digest"],
                units=units,
                mel=mel,
                f0=torch.from_numpy(row["f"]),
                rms=rms,
            )
        )
    torch.save(bank, base / "views.pt")
    train = [r for r in bank if r["split"] == "train"]
    f = torch.cat([r["f0"] for r in train])
    save(
        base / "features.json",
        dict(
            train=len(train),
            val=len(bank) - len(train),
            voiced_hz=torch.quantile(
                f[f > 0], torch.tensor([0.05, 0.5, 0.95])
            ).tolist(),
        ),
    )
    sf.write(
        base / "reference.wav", next(c["y"] for c in clips if c["split"] == "val"), RATE
    )
    return sorted(set(labels.values())), sum(
        float((r["f0"] > 0).float().mean()) > 0.55 for r in train
    )


def prepare_character(cfg, run, folder, device):
    from ..acoustic import v6_data

    clips = candidates(cfg, run, device)
    partition(clips)
    manifest = run / "samples.json"
    for row in clips:
        row["name"] = row["digest"] + ".wav"
        sf.write(folder / row["name"], row.pop("y"), RATE, subtype="FLOAT")
        row.pop("f")
        if "guide" in row:
            torch.save(row.pop("guide"), folder / (row["name"] + ".guide"))
            row["aligned"] = True
    save(manifest, clips)
    print("提取 Whisper、ContentVec 与音素边界", len(clips), "段", flush=True)
    v6_data.prepare(
        manifest,
        folder,
        MODELS,
        folder / "features",
        device,
        filter_harmony=cfg["kind"] != "speech",
        v62=cfg["version"] in LEAD_VERSIONS,
        v64=cfg["version"] in ("6.4", "6.5"),
    )
    return manifest


def train_character(cfg, run, device):
    from tempfile import TemporaryDirectory

    with TemporaryDirectory(dir=run) as tmp:
        folder = Path(tmp)
        prepare_character(cfg, run, folder, device)
        return fit_character(cfg, run, folder, device)


def initialize_role(cfg, run, stage):
    from .library import voices, can_initialize, read
    from ..acoustic.features import verify

    previous = voices().get(cfg["init_model"], {})
    if not can_initialize(previous, cfg["version"], cfg["role"]):
        raise ValueError("续训仅支持同角色的独立 ContentVec 模型")
    base = previous["bundle"]
    profile = read(base / "v6-role.json")
    try:
        verify(run / "samples.json", profile["manifest_sha256"])
    except ValueError as error:
        raise ValueError(
            "续训样本与原角色清单不符，请核对素材、切分和预处理设置"
        ) from error
    verify(previous["checkpoint"], profile["checkpoint_sha256"])
    for name in ("generator.ts", "base.json"):
        shutil.copyfile(base / name, stage / name)
    return previous["checkpoint"]


def fit_character(cfg, run, folder, device):
    settings = cfg["v6_settings"].copy()
    steps = settings.pop("joint")
    from ..acoustic import v6_rvc

    stage = folder / "role"
    stage.mkdir()
    init = None
    rvc_steps = settings.pop("rvc_steps")
    if cfg.get("init_model"):
        init = initialize_role(cfg, run, stage)
        print("已校验同角色清单和权重，复用独立 RVC", cfg["init_model"], flush=True)
    else:
        v6_rvc.fit(
            folder / "features",
            v6_rvc.source(ROOT / "tools"),
            stage,
            device,
            rvc_steps,
            settings["seed"],
            settings["batch_size"],
        )
    if device == "cuda":
        torch.cuda.empty_cache()
    return finish_character(cfg, run, folder, device, steps, settings, init=init)


def finish_character(cfg, run, folder, device, steps, settings, *, init=None):
    from ..acoustic.v6_train import fit, write_profile
    from ..acoustic import v6_content, v6_tone, v64_phone, v65_generator

    stage = folder / "role"
    manifest = run / "samples.json"
    print("V6 角色生成器已就绪 · 冻结预热与联合微调", steps, flush=True)
    fit(
        folder / "features",
        stage,
        stage / "v6.pt",
        device,
        steps,
        voice=cfg["role"],
        phrase=cfg.get("phrase", False),
        v64=cfg["version"] == "6.4",
        v65=cfg["version"] == "6.5",
        init=init,
        **settings,
    )
    if not (stage / "v6.pt").is_file():
        raise ValueError("验证未产生有效权重")
    if cfg.get("diction36"):
        from ..acoustic import v65_diction

        curve = v65_diction.fit(
            folder / "features", MODELS, stage, device, seed=settings["seed"]
        )
        save(
            run / "diction36.json",
            dict(curve=curve, weights=v65_diction.signature(stage / v65_diction.FILE)),
        )
    shutil.copyfile(stage / "v6.json", run / "v6.json")
    profile = dict(
        cfg["v6_settings"],
        content=v6_content.FORMAT,
        phrase_readback=cfg.get("phrase", False),
        frontend="v6.2" if cfg["version"] in LEAD_VERSIONS else "v6",
    )
    if cfg["version"] in ("6.4", "6.5"):
        profile.update(
            frontend="v6.4", phrase_readback=True, articulation=v64_phone.FORMAT
        )
    if cfg["version"] == "6.5":
        profile.update(frontend="v6.5", generator=v65_generator.FORMAT)
    if init is not None:
        profile.update(init_model=cfg["init_model"], rvc_steps=0)
    write_profile(
        stage,
        cfg["role"],
        manifest,
        profile,
        cfg["kind"],
        spectrum=v6_tone.calibration(folder / "features"),
    )
    (ROOT / "model").mkdir(exist_ok=True)
    stage.rename(ROOT / "model" / run.name)
    save(run / "voice-ready.json", dict(name=cfg["role"], labels=[]))
    return []


def train(cfg, run, device):
    if cfg["version"] in V6_VERSIONS:
        return train_character(cfg, run, device)
    if cfg["version"] != "3.6":
        raise ValueError("已停用的训练版本")
    base = run / "base"
    model = run / "range"
    name = cfg["role"]
    labels, voiced = prepare(cfg, run, device)
    print("训练声学底模", name, cfg["steps"], "步", flush=True)
    nsf_train.fit(base, cfg["steps"], device, 42, consistent=True)
    nsf_train.package(
        base,
        MODELS,
        ROOT / "tools/vocoder/pcnsf2025.oudep",
        base / "reference.wav",
        name,
    )
    common = dict(device=device, voice=name)
    views = base / "views.pt"
    if cfg["expand"] and voiced >= curriculum.PAIRS:
        print("音域反馈 · 95% 通过阈值", flush=True)
        try:
            curriculum.train(
                SimpleNamespace(
                    **common,
                    model=base,
                    output=model,
                    resume=None,
                    limit=12,
                    clock=3,
                    batch_size=6,
                    steps=96,
                )
            )
        except ValueError as e:
            if "No new stage passed" not in str(e):
                raise
            print("首级未通过，保留原调底模", flush=True)
    else:
        print("音域扩展已关闭或高有声比例片段不足 16 段，使用原调", flush=True)
        model.mkdir()
        with views.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        save(
            model / "training.json",
            dict(identity=dict(voice=name, views=digest), last=0),
        )
    if not (model / "bundle").exists():
        shutil.copytree(base / "bundle", model / "bundle")
    print("训练浅扩散", cfg["diffSteps"], "步", flush=True)
    common.update(model=model, views=views)
    diffusion.train(
        SimpleNamespace(
            **common,
            steps=cfg["diffSteps"],
            resume=None,
            batch_size=6,
            output=run / "diffusion",
        )
    )
    if labels:
        print("训练对比学习与声线注意力", labels, flush=True)
        styles.train(
            SimpleNamespace(
                **common,
                steps=cfg["styleSteps"],
                labels=run / "labels.json",
                output=run / "styles",
            )
        )
    publish(
        run.name,
        model / "bundle",
        run / "diffusion/best.pt",
        run / "styles/styles.pt",
        labels,
    )
    save(run / "voice-ready.json", dict(name=name, labels=labels))
    return labels
